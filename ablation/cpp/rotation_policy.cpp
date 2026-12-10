// Isolated explicit-route trial; based on the preserved rotation_keys.cpp runner.
#include "rotation_policy.h"
#include "../../ckks_fides/streamed.h"
#include "../../ckks/io.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include <streambuf>
using namespace keytrial;

class Counter : public std::streambuf {
public:uint64_t bytes=0;
protected:
    std::streamsize xsputn(const char*,std::streamsize n)override{bytes+=n;return n;}
    int_type overflow(int_type c)override{if(!traits_type::eq_int_type(c,traits_type::eof()))bytes++;return traits_type::not_eof(c);}
};
template<class F> uint64_t count(F write){Counter b;std::ostream out(&b);write(out);check(bool(out),"Count serialization failed");return b.bytes;}
template<class T> uint64_t bytes(const T& x){return count([&](std::ostream& out){Serial::Serialize(x,out,SerType::BINARY);});}
void config(PolicyBackend& b,const fs::path& path){
    auto cp=std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(b.cc->GetCryptoParameters());
    std::ofstream f(path);f<<"{\"library\":\"OpenFHE 1.5.0\",\"ring_dimension\":"<<b.cc->GetRingDimension()<<",\"slots\":32768,\"depth\":30,\"scale_bits\":40,\"first_modulus_bits\":60,\"security\":\"HEStd_128_classic\",\"digits\":3,\"Q\":[";
    bool first=true;for(auto& q:cp->GetElementParams()->GetParams()){if(!first)f<<',';first=false;f<<'"'<<q->GetModulus()<<'"';}
    f<<"],\"P\":[";first=true;for(auto& q:cp->GetParamsP()->GetParams()){if(!first)f<<',';first=false;f<<'"'<<q->GetModulus()<<'"';}f<<"]}\n";
}
void micro(PolicyBackend& b,const std::vector<int32_t>& rotations,const fs::path& out){
    std::ofstream f(out/"micro.jsonl");f<<std::setprecision(17);
    for(unsigned level:{0u,9u,23u,28u}){
        Vec value(SLOTS);for(int i=0;i<SLOTS;i++)value[i]=.2*std::sin(i*.013)+.05*std::cos(i*.037);
        auto x=b.encrypt(value,level);
        // A batch also validates prefix sharing, signed/wrapped offsets, and
        // hoisting through intermediate ciphertexts (not just a few examples).
        auto batched=b.fast_rotations(x,rotations);
        for(size_t j=0;j<rotations.size();j++){
            auto expected=fx::rotate(value,rotations[j]);
            auto direct=b.rotate(x,rotations[j]);
            for(auto pair:{std::make_pair("batch",batched[j]),std::make_pair("single",direct)}){
                auto decoded=b.decrypt(pair.second);double error=maxerr(decoded,expected);
                check(pair.second->GetLevel()==level&&pair.second->GetNoiseScaleDeg()==1,"Micro metadata");
                f<<"{\"mode\":\""<<pair.first<<"\",\"rotation\":"<<rotations[j]<<",\"level\":"<<level<<",\"max_abs_normalized\":"<<error<<"}\n";f.flush();
                check(std::isfinite(error)&&error<1e-4,"Micro error failed");
            }
        }
        std::cout<<"MICRO level="<<level<<" rotations="<<rotations.size()<<" passed"<<std::endl;
    }
}
int main(int argc,char** argv){try{
    check(argc==6,"Usage: xinet_rotation_policy micro|run POLICY WEIGHTS SAMPLE NEW_OUTPUT");
    const std::string mode=argv[1];auto policy=load_policy(argv[2]);const int key_count=policy.keys.size();
    check(mode=="micro"||mode=="run","Unknown mode");
    omp_set_dynamic(0);omp_set_num_threads(2);check(OpenFHEParallelControls.GetMachineThreads()==2,"Set OMP_NUM_THREADS=2");
    fs::path out=argv[5];check(!fs::exists(out),"New output required");fs::create_directories(out);
    auto w=load(argv[3]);auto sample=load(argv[4]);auto plans=programs(graph(),w);auto requested=all_rotations(plans);
    check(requested.size()==43,"Expected original 43-key graph");
    std::vector<int32_t> targets(requested.begin(),requested.end());
    for(int k:targets)check(policy.paths.count(k),"Missing route");
    auto keys=policy.keys;
    auto start=Clock::now();PolicyBackend b(policy.paths);double context_seconds=seconds(start);config(b,out/"context.json");
    start=Clock::now();b.keys=b.cc->KeyGen();double keypair_seconds=seconds(start);
    start=Clock::now();b.cc->EvalMultKeyGen(b.keys.secretKey);double mult_keygen_seconds=seconds(start);
    start=Clock::now();b.cc->EvalRotateKeyGen(b.keys.secretKey,keys);double rotation_keygen_seconds=seconds(start);
    check(b.cc->GetEvalAutomorphismKeyMap(b.keys.secretKey->GetKeyTag()).size()==keys.size(),"Unexpected stored rotation key count");
    auto context_bytes=bytes(b.cc);
    auto mult_bytes=count([&](std::ostream& s){check(b.cc->SerializeEvalMultKey(s,SerType::BINARY,b.keys.secretKey->GetKeyTag()),"Mult serialize");});
    auto rotation_bytes=count([&](std::ostream& s){check(b.cc->SerializeEvalAutomorphismKey(s,SerType::BINARY,b.keys.secretKey->GetKeyTag()),"Rot serialize");});
    std::ofstream setup(out/"setup.json");setup<<std::setprecision(17)<<"{\"rotation_keys\":"<<keys.size()<<",\"context_seconds\":"<<context_seconds
        <<",\"keypair_seconds\":"<<keypair_seconds<<",\"relinearization_keygen_seconds\":"<<mult_keygen_seconds<<",\"rotation_keygen_seconds\":"<<rotation_keygen_seconds
        <<",\"total_keygen_seconds\":"<<keypair_seconds+mult_keygen_seconds+rotation_keygen_seconds<<",\"context_bytes\":"<<context_bytes
        <<",\"relinearization_key_bytes\":"<<mult_bytes<<",\"rotation_key_bytes\":"<<rotation_bytes<<",\"session_upload_bytes\":"<<context_bytes+mult_bytes+rotation_bytes
        <<",\"key_setup_rss_kib\":"<<rss_kib()<<",\"key_setup_peak_rss_kib\":"<<peak_kib()<<",\"rotation_indices\":[";
    for(size_t i=0;i<keys.size();i++){if(i)setup<<',';setup<<keys[i];}setup<<"]}\n";setup.close();
    std::cout<<"SETUP keys="<<keys.size()<<" bytes="<<context_bytes+mult_bytes+rotation_bytes<<" keygen_s="<<keypair_seconds+mult_keygen_seconds+rotation_keygen_seconds<<" rss_kib="<<rss_kib()<<std::endl;
    if(mode=="micro"){micro(b,targets,out);return 0;}
    auto packed=pack(sample.at("input").data,{3,128});start=Clock::now();Encrypted input;
    for(auto& x:packed)input.push_back(b.encrypt(x));
    double encryption_seconds=seconds(start);
    const auto input_bytes=bytes(input);
    fxgpu::BasicServer<PolicyBackend> server(b,w,plans,8);b.reset_counts();
    std::ofstream trace(out/"layers.jsonl");trace<<std::setprecision(17);
    double previous_prepare=0;uint64_t previous_rotations=0;auto layer_start=Clock::now();auto eval_start=layer_start;
    auto result=network<Encrypted>(graph(),std::move(input),
        [&](const Op& o,const Encrypted& x){return server.linear(o,x);},
        [&](const Op& o,const Encrypted& x){return server.polynomial(o,x);},
        [&](const Op& o,const Encrypted& x,const Encrypted& y){return server.add(o,x,y);},
        [&](const Op& o,const Encrypted& x){
            double wall=seconds(layer_start),prep=server.meter.preparation-previous_prepare;
            trace<<"{\"stage\":\""<<o.name<<"\",\"wall_seconds\":"<<wall<<",\"preparation_seconds\":"<<prep<<",\"online_seconds\":"<<wall-prep
                 <<",\"level\":"<<x[0]->GetLevel()<<",\"physical_rotations\":"<<b.physical_rotations-previous_rotations<<",\"rss_kib\":"<<rss_kib()<<",\"peak_rss_kib\":"<<peak_kib()<<"}\n";trace.flush();
            std::cout<<"LAYER "<<o.name<<" online="<<wall-prep<<" prep="<<prep<<" rotations="<<b.physical_rotations-previous_rotations<<std::endl;
            previous_prepare=server.meter.preparation;previous_rotations=b.physical_rotations;layer_start=Clock::now();
        });
    double wall=seconds(eval_start),online=wall-server.meter.preparation;auto memory=peak_kib();
    auto output_bytes=bytes(result);start=Clock::now();Packed decoded;for(auto& ct:result)decoded.push_back(b.decrypt(ct));
    auto y=unpack(decoded,{3,128});double decryption_seconds=seconds(start);write_raw(out/"decrypted.f64",y);
    double maximum=0,square=0;const auto& reference=sample.at("pytorch_fp64").data;
    for(size_t i=0;i<y.size();i++){check(std::isfinite(y[i]),"Nonfinite result");double d=(y[i]-reference[i])*127.5;maximum=std::max(maximum,std::abs(d));square+=d*d;}
    bool precision=maximum<.1&&std::sqrt(square/y.size())<.01;
    auto n=server.counts;
    bool counts_match=n.rotate==946&&n.ctpt==15240&&n.ctct==16&&n.rescale==740&&n.encode==15307&&b.logical_rotations==n.rotate;
    check(result.size()==2&&result[0]->GetLevel()==29&&result[0]->GetNoiseScaleDeg()==1,"Final layout differs");
    std::ofstream f(out/"metrics.json");f<<std::setprecision(17)<<"{\"rotation_keys\":"<<key_count<<",\"full_network\":true,\"threads\":2,\"tile\":8"
        <<",\"encryption_seconds\":"<<encryption_seconds<<",\"decryption_seconds\":"<<decryption_seconds<<",\"input_ciphertext_bytes\":"<<input_bytes<<",\"output_ciphertext_bytes\":"<<output_bytes
        <<",\"server_wall_seconds\":"<<wall<<",\"preparation_seconds\":"<<server.meter.preparation<<",\"online_segment_seconds\":"<<online
        <<",\"peak_rss_kib\":"<<memory<<",\"logical_rotations\":"<<b.logical_rotations<<",\"physical_rotations\":"<<b.physical_rotations<<",\"explicit_hoists\":"<<b.explicit_hoists
        <<",\"ctpt\":"<<n.ctpt<<",\"ctct\":"<<n.ctct<<",\"rescales\":"<<n.rescale<<",\"encodes\":"<<n.encode
        <<",\"final_level\":29,\"final_ciphertexts\":2,\"counts_match\":"<<(counts_match?"true":"false")<<",\"precision_pass\":"<<(precision?"true":"false")
        <<",\"phase_seconds\":{";bool first=true;for(auto& [name,time]:server.meter.operations){if(!first)f<<',';first=false;f<<'"'<<name<<"\":"<<time;}f<<"},\"vs_fp64\":";error_json(f,y,reference);
    f<<",\"vs_fp32\":";error_json(f,y,sample.at("pytorch_fp32").data);f<<"}\n";f.close();
    std::cout<<"DONE keys="<<key_count<<" wall="<<wall<<" online="<<online<<" max_error_pixels="<<maximum<<" rss_kib="<<memory<<std::endl;
    check(precision&&counts_match,"Precision or operation counts failed");return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
