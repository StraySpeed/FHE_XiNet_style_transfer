// Client-only audit. No model evaluation, weight plaintext cache, or network I/O.
#include "schedule.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include <sstream>
#include <streambuf>
using namespace abl;

// Feed the real binary serializer into a counting sink: no multi-GB key blob
// is retained or written to disk. This measures bytes, not network throughput.
class CountBuffer : public std::streambuf {
public:
    uint64_t count=0;
protected:
    std::streamsize xsputn(const char*,std::streamsize n) override {count+=n;return n;}
    int_type overflow(int_type c) override {
        if(!traits_type::eq_int_type(c,traits_type::eof()))count++;
        return traits_type::not_eof(c);
    }
};
template<class F> uint64_t count_bytes(F write){CountBuffer b;std::ostream s(&b);write(s);check(bool(s),"Serialization failed");return b.count;}
template<class T> uint64_t object_bytes(const T& x){return count_bytes([&](std::ostream& s){Serial::Serialize(x,s,SerType::BINARY);});}
template<class T> std::string serialize(const T& x){std::ostringstream s(std::ios::binary);Serial::Serialize(x,s,SerType::BINARY);return s.str();}
template<class T> T deserialize(const std::string& b){T x;std::istringstream s(b,std::ios::binary);Serial::Deserialize(x,s,SerType::BINARY);check(bool(s),"Deserialization failed");return x;}
double median(std::vector<double> x){std::sort(x.begin(),x.end());size_t m=x.size()/2;return x.size()%2?x[m]:(x[m-1]+x[m])/2;}
void timing_json(std::ostream& f,const std::vector<double>& x){
    f<<"{\"median_seconds\":"<<median(x)<<",\"min_seconds\":"<<*std::min_element(x.begin(),x.end())
     <<",\"max_seconds\":"<<*std::max_element(x.begin(),x.end())<<",\"samples_seconds\":[";
    for(size_t i=0;i<x.size();i++){if(i)f<<',';f<<x[i];}f<<"]}";
}
std::vector<uint8_t> postprocess(const Vec& y,bool hypothetical_sigmoid){
    const size_t plane=128*128;std::vector<uint8_t> rgb(plane*3);
    for(size_t p=0;p<plane;p++)for(size_t c=0;c<3;c++){
        double x=y[(2-c)*plane+p];
        double v=hypothetical_sigmoid?255/(1+std::exp(-x)):(x+1)*127.5;
        rgb[p*3+c]=static_cast<uint8_t>(std::nearbyint(std::clamp(v,0.,255.)));
    }
    return rgb;
}
int main(int argc,char** argv){try{
    check(argc>=5,"Usage: xinet_client_cost WEIGHTS NEW_OUTPUT REPEATS SAMPLE...");
    fs::path out=argv[2];int repeats=std::stoi(argv[3]);check(repeats>=2,"At least two repeats");
    check(!fs::exists(out),"Output already exists");fs::create_directories(out);
    omp_set_dynamic(0);omp_set_num_threads(2);check(OpenFHEParallelControls.GetMachineThreads()==2,"Set OMP_NUM_THREADS=2");
    Options c;c.depth=30;auto w=load(argv[1]);configure_weights(w,c);auto first=load(argv[4]);
    auto s=scope(w,first,c);auto p=programs(s.ops,w);auto plan=schedule(s,p,c);
    auto began=Clock::now();auto cc=make_context(c);double context_time=seconds(began);
    check(key_gib(cc,plan.n.keys.size())<=12,"Key memory gate");
    began=Clock::now();auto keys=cc->KeyGen();double pair_time=seconds(began);
    began=Clock::now();cc->EvalMultKeyGen(keys.secretKey);double mult_time=seconds(began);
    std::vector<int32_t> rotations(plan.n.keys.begin(),plan.n.keys.end());
    began=Clock::now();cc->EvalRotateKeyGen(keys.secretKey,rotations);double rotation_time=seconds(began);
    began=Clock::now();auto context_bytes=object_bytes(cc),public_bytes=object_bytes(keys.publicKey),private_bytes=object_bytes(keys.secretKey);
    auto mult_bytes=count_bytes([&](std::ostream& f){check(cc->SerializeEvalMultKey(f,SerType::BINARY,keys.secretKey->GetKeyTag()),"Mult serialization");});
    auto rotation_bytes=count_bytes([&](std::ostream& f){check(cc->SerializeEvalAutomorphismKey(f,SerType::BINARY,keys.secretKey->GetKeyTag()),"Rotation serialization");});
    double key_count_seconds=seconds(began);
    std::ofstream setup(out/"setup.json");setup<<std::setprecision(17)
        <<"{\"probe\":\"client-only, no full encrypted inference\",\"library\":\"OpenFHE 1.5.0\",\"threads\":2"
        <<",\"ring_dimension\":"<<cc->GetRingDimension()<<",\"slots\":"<<SLOTS<<",\"depth_budget\":30,\"output_level\":"<<plan.level
        <<",\"rotation_keys\":"<<rotations.size()<<",\"context_seconds\":"<<context_time<<",\"keypair_seconds\":"<<pair_time
        <<",\"relinearization_keygen_seconds\":"<<mult_time<<",\"rotation_keygen_seconds\":"<<rotation_time
        <<",\"context_bytes\":"<<context_bytes<<",\"public_key_bytes_optional_upload\":"<<public_bytes
        <<",\"secret_key_bytes_client_only\":"<<private_bytes<<",\"relinearization_key_bytes\":"<<mult_bytes
        <<",\"rotation_key_bytes\":"<<rotation_bytes<<",\"minimal_session_upload_bytes\":"<<context_bytes+mult_bytes+rotation_bytes
        <<",\"key_counting_serializer_seconds\":"<<key_count_seconds<<",\"peak_rss_kib\":"<<peak_kib()<<"}\n";
    for(int arg=4;arg<argc;arg++){
        auto sample=load(argv[arg]);auto values=sample.at("input").data;auto reference=sample.at("h1g1").data;
        auto packed_input=pack(values,{3,128});auto packed_output=pack(reference,{3,128});
        // A real ciphertext at the same final level/scale/components as the
        // server result. Its plaintext is the preserved reference, not an HE
        // inference result. Serialized size is value-independent for this codec.
        Encrypted output;for(auto& v:packed_output)output.push_back(cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(v,1,plan.level)));
        for(auto& ct:output)check(ct->GetLevel()==29&&ct->GetNoiseScaleDeg()==1&&ct->GetElements().size()==2,"Unexpected output layout");
        uint64_t upload=0,download=0;double max_roundtrip=0,input_roundtrip_pixels=0;
        std::map<std::string,std::vector<double>> times;
        Vec decoded;
        for(int r=-2;r<repeats;r++){
            auto record=[&](const std::string& name,Clock::time_point t){if(r>=0)times[name].push_back(seconds(t));};
            auto t=Clock::now();Encrypted input;for(auto& v:packed_input)input.push_back(cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(v)));
            record("encode_encrypt",t);
            t=Clock::now();auto wire=serialize(input);record("input_serialize_to_memory",t);
            check(wire.size()==object_bytes(input),"Counting serializer disagrees with real buffer");upload=wire.size();
            t=Clock::now();auto imported_input=deserialize<Encrypted>(wire);record("input_deserialize",t);
            // Validate that serialization preserves the encrypted input, too.
            if(r==0){Packed input_decoded;for(size_t i=0;i<imported_input.size();i++){
                    check(imported_input[i]->GetElements()==input[i]->GetElements(),"Serialization changed ciphertext coefficients");
                    Plaintext d;cc->Decrypt(keys.secretKey,imported_input[i],&d);d->SetLength(SLOTS);input_decoded.push_back(d->GetRealPackedValue());}
                input_roundtrip_pixels=maxerr(unpack(input_decoded,{3,128}),values)*127.5;
                check(input_roundtrip_pixels<.1,"Input fresh-encryption precision gate: "+std::to_string(input_roundtrip_pixels));}
            t=Clock::now();wire=serialize(output);record("output_serialize_to_memory",t);
            check(wire.size()==object_bytes(output),"Output size counter mismatch");download=wire.size();
            t=Clock::now();auto imported_output=deserialize<Encrypted>(wire);record("output_deserialize",t);
            t=Clock::now();Packed unpacked;for(auto& ct:imported_output){Plaintext d;cc->Decrypt(keys.secretKey,ct,&d);d->SetLength(SLOTS);unpacked.push_back(d->GetRealPackedValue());}
            decoded=unpack(unpacked,{3,128});record("decrypt_decode_unpack",t);
            max_roundtrip=std::max(max_roundtrip,maxerr(decoded,reference)*127.5);
        }
        check(max_roundtrip<.1,"Output template round-trip failed");
        volatile uint64_t sink=0;
        for(int r=-10;r<1000;r++)for(bool hypothetical:{false,true}){
            auto t=Clock::now();auto rgb=postprocess(decoded,hypothetical);double elapsed=seconds(t);
            sink+=rgb[size_t(r+10)%rgb.size()];
            if(r>=0)times[hypothetical?"hypothetical_sigmoid_rgb_not_model":"actual_affine_clip_round_rgb"].push_back(elapsed);
        }
        auto name=fs::path(argv[arg]).stem().string();std::ofstream f(out/(name+".json"));f<<std::setprecision(17)
            <<"{\"sample\":\""<<name<<"\",\"repeats\":"<<repeats<<",\"warmup\":2,\"input_ciphertexts\":"<<packed_input.size()
            <<",\"output_ciphertexts\":"<<output.size()<<",\"input_ciphertext_bytes\":"<<upload<<",\"output_ciphertext_bytes\":"<<download
            <<",\"plain_rgb_bytes\":49152,\"input_roundtrip_max_pixels\":"<<input_roundtrip_pixels<<",\"input_serialization_coefficients_unchanged\":true,\"output_template_roundtrip_max_pixels\":"<<max_roundtrip
            <<",\"output_is_level_matched_template\":true,\"full_inference_executed\":false,\"timings\":{";
        bool first_time=true;for(auto& kv:times){if(!first_time)f<<',';first_time=false;f<<'"'<<kv.first<<"\":";timing_json(f,kv.second);}f<<"}}\n";
        std::cout<<name<<" upload="<<upload<<" download="<<download<<" encrypt_s="<<median(times["encode_encrypt"])
                 <<" decrypt_s="<<median(times["decrypt_decode_unpack"])<<" post_s="<<median(times["actual_affine_clip_round_rgb"])<<" checksum="<<sink<<std::endl;
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
