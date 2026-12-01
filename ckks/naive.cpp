#include "io.h"

Vec plain_network(const Weights& w,const Vec& x){auto ops=graph();
    auto one=[&](const Op& o,const Vec& a){return direct(o,w,a);};
    return network<Vec>(ops,x,one,one,[&](const Op& o,const Vec& a,const Vec& b){return direct(o,w,a,b);},[](const Op&,const Vec&){});
}
void plaintext(const Weights& w,const Weights& sample,const fs::path& output){
    const auto& x=sample.at("input").data;Vec y=plain_network(w,x);
    check(maxerr(y,sample.at("pytorch_fp64").data)<1e-9,"C++ plaintext differs from PyTorch FP64");
    Vec times;for(int i=0;i<10;i++){auto start=Clock::now();y=plain_network(w,x);times.push_back(seconds(start));}
    std::sort(times.begin(),times.end());
    std::ofstream out(output/"plaintext.json");out<<std::setprecision(17);
    out<<"{\"backend\":\"C++ FP64 direct convolution; PyTorch parity verified\",\"threads\":2,\"warmup_runs\":1,\"timed_runs\":10,\"median_seconds\":"<<(times[4]+times[5])/2
       <<",\"min_seconds\":"<<times.front()<<",\"max_seconds\":"<<times.back()<<",\"peak_rss_kib\":"<<peak_kib()<<",\"rss_kib\":"<<rss_kib()<<",\"vs_pytorch_fp64\":";
    error_json(out,y,sample.at("pytorch_fp64").data);out<<",\"vs_pytorch_fp32\":";error_json(out,y,sample.at("pytorch_fp32").data);out<<"}\n";
    write_raw(output/"plaintext.f64",y);
    std::cout<<"PLAINTEXT median_seconds="<<(times[4]+times[5])/2<<" peak_rss_kib="<<peak_kib()<<std::endl;
}
void verify_packing(const Weights& w,const Weights& sample,const Programs& p,const fs::path& output){
    auto ops=graph();std::vector<Vec> direct_values(ops.size()+1);direct_values[0]=sample.at("input").data;
    std::vector<Packed> packed_values(ops.size()+1);packed_values[0]=pack(direct_values[0],{3,128});
    auto refs=uses(ops);std::ofstream report(output/"packing.jsonl");report<<std::setprecision(17);
    for(size_t i=0;i<ops.size();i++){
        const auto& o=ops[i];direct_values[i+1]=direct(o,w,direct_values[o.a],o.b>=0?direct_values[o.b]:Vec{});
        if(o.kind==Kind::Poly)packed_values[i+1]=packed_poly(o,w,packed_values[o.a]);
        else if(o.kind==Kind::Add)packed_values[i+1]=packed_add(packed_values[o.a],packed_values[o.b]);
        else packed_values[i+1]=packed_linear(p.at(o.name),w,packed_values[o.a]);
        double err=maxerr(unpack(packed_values[i+1],o.out),direct_values[i+1]);
        report<<"{\"layer\":\""<<o.name<<"\",\"max_abs_error\":"<<err<<"}\n";report.flush();
        check(err<1e-9,"Packed operator differs at "+o.name);std::cout<<"PACKING "<<o.name<<" error="<<err<<std::endl;
        if(--refs[o.a]==0){direct_values[o.a].clear();direct_values[o.a].shrink_to_fit();packed_values[o.a].clear();}
        if(o.b>=0&&--refs[o.b]==0){direct_values[o.b].clear();direct_values[o.b].shrink_to_fit();packed_values[o.b].clear();}
    }
    check(maxerr(direct_values.back(),sample.at("pytorch_fp64").data)<1e-9,"Packed network/PyTorch mismatch");
}
void plan(const Programs& p,const fs::path& output){
    auto cc=context();auto cp=std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
    std::ofstream out(output/"plan.json");out<<"{\"library\":\"OpenFHE 1.5.0\",\"scheme\":\"RNS-CKKS\",\"security\":\"HEStd_128_classic\",\"secret\":\"UNIFORM_TERNARY\",\"scaling\":\"FLEXIBLEAUTO\",\"key_switch\":\"HYBRID\",\"large_digits\":3,\"depth_budget\":30,\"expected_final_level\":29,\"scale_bits\":40,\"first_modulus_bits\":60,\"ring_dimension\":"<<cc->GetRingDimension()
       <<",\"slots\":"<<SLOTS<<",\"logQ_bits_ceiling\":"<<cp->GetElementParams()->GetModulus().GetMSB()<<",\"logP_bits_ceiling\":"<<cp->GetParamsP()->GetModulus().GetMSB()<<",\"rotations\":[";
    bool first=true;for(int r:all_rotations(p)){if(!first)out<<',';out<<r;first=false;}out<<"],\"linear_operators\":[";first=true;
    for(auto& kv:p){auto& z=kv.second;if(!first)out<<',';first=false;out<<"{\"name\":\""<<kv.first<<"\",\"diagonals\":"<<z.diagonals()<<",\"input_ct\":"<<Layout(z.op.in).chunks()<<",\"output_ct\":"<<Layout(z.op.out).chunks()<<"}";}
    out<<"]}\n";std::cout<<"PLAN N="<<cc->GetRingDimension()<<" rotations="<<all_rotations(p).size()<<std::endl;
}
void encrypted(const Weights& w,const std::vector<std::string>& sample_paths,const Programs& p,const fs::path& output,int stop_after){
    auto start=Clock::now();auto cc=context();double context_seconds=seconds(start);
    auto rotations=all_rotations(p);std::vector<int32_t> indices(rotations.begin(),rotations.end());
    std::cout<<"KEYGEN begin rotations="<<indices.size()<<" rss_kib="<<rss_kib()<<std::endl;
    start=Clock::now();auto keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);cc->EvalRotateKeyGen(keys.secretKey,indices);double key_seconds=seconds(start);
    long setup_rss=rss_kib();std::cout<<"KEYGEN done seconds="<<key_seconds<<" rss_kib="<<setup_rss<<" peak_kib="<<peak_kib()<<std::endl;
    std::ofstream setup(output/"setup.json");setup<<std::setprecision(17)<<"{\"context_seconds\":"<<context_seconds<<",\"keygen_seconds\":"<<key_seconds<<",\"rotation_keys\":"<<indices.size()<<",\"setup_rss_kib\":"<<setup_rss<<",\"setup_peak_rss_kib\":"<<peak_kib()<<"}\n";setup.close();
    for(auto& path:sample_paths){
        auto sample=load(path);fs::path dir=output/fs::path(path).stem();fs::create_directories(dir);
        std::ofstream trace(dir/"layers.jsonl");trace<<std::setprecision(17);
        start=Clock::now();auto px=pack(sample.at("input").data,{3,128});Encrypted input;
        for(auto& v:px)input.push_back(cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(v)));
        double encryption_seconds=seconds(start);
        // Secret key remains in this client scope, never supplied to Server.
        Server server(cc,w,p);auto ops=graph();if(stop_after>0)ops.resize(stop_after);
        auto layer_start=Clock::now();auto evaluation_start=layer_start;
        auto output_ct=network<Encrypted>(ops,std::move(input),[&](const Op& o,const Encrypted& a){return server.linear(o,a);},
            [&](const Op& o,const Encrypted& a){return server.polynomial(o,a);},
            [&](const Op& o,const Encrypted& a,const Encrypted& b){return server.add(o,a,b);},
            [&](const Op& o,const Encrypted& a){double elapsed=seconds(layer_start);layer_start=Clock::now();
                trace<<"{\"layer\":\""<<o.name<<"\",\"seconds\":"<<elapsed<<",\"level\":"<<a[0]->GetLevel()<<",\"scale_degree\":"<<a[0]->GetNoiseScaleDeg()<<",\"ciphertexts\":"<<a.size()<<",\"rss_kib\":"<<rss_kib()<<",\"peak_rss_kib\":"<<peak_kib()<<"}\n";trace.flush();
                std::cout<<"LAYER "<<fs::path(path).stem().string()<<" "<<o.name<<" seconds="<<elapsed<<" level="<<a[0]->GetLevel()<<" rss_kib="<<rss_kib()<<std::endl;});
        double evaluate_seconds=seconds(evaluation_start);long inference_peak=peak_kib();
        start=Clock::now();Packed result;for(auto& ct:output_ct){Plaintext d;cc->Decrypt(keys.secretKey,ct,&d);d->SetLength(SLOTS);result.push_back(d->GetRealPackedValue());}
        Vec y=unpack(result,ops.back().out);double decryption_seconds=seconds(start);
        Vec reference;
        if(stop_after>0){auto one=[&](const Op& o,const Vec& a){return direct(o,w,a);};reference=network<Vec>(ops,sample.at("input").data,one,one,[&](const Op& o,const Vec& a,const Vec& b){return direct(o,w,a,b);},[](const Op&,const Vec&){});}
        else reference=sample.at("pytorch_fp64").data;
        write_raw(dir/"decrypted.f64",y);
        auto& n=server.counts;std::ofstream metric(dir/"metrics.json");metric<<std::setprecision(17);
        metric<<"{\"full_network\":"<<(stop_after>0?"false":"true")<<",\"input\":\""<<fs::path(path).stem().string()<<"\",\"threads\":2,\"encryption_seconds\":"<<encryption_seconds<<",\"server_seconds\":"<<evaluate_seconds<<",\"decryption_seconds\":"<<decryption_seconds
              <<",\"peak_rss_kib\":"<<inference_peak<<",\"rss_kib\":"<<rss_kib()<<",\"final_level\":"<<output_ct[0]->GetLevel()<<",\"final_scale_degree\":"<<output_ct[0]->GetNoiseScaleDeg()<<",\"final_ciphertexts\":"<<output_ct.size()<<",\"intermediate_decryptions\":0,\"bootstraps\":0,\"rotations\":"<<n.rotate<<",\"ct_pt_multiplications\":"<<n.ctpt<<",\"ct_ct_multiplications\":"<<n.ctct<<",\"plaintext_encodes\":"<<n.encode<<",\"rescale_calls\":"<<n.rescale<<",\"vs_fp64\":";
        error_json(metric,y,reference);
        if(stop_after==0){metric<<",\"vs_pytorch_fp32\":";error_json(metric,y,sample.at("pytorch_fp32").data);}
        metric<<"}\n";metric.close();
        std::cout<<"DONE "<<fs::path(path).stem().string()<<" server_seconds="<<evaluate_seconds<<" max_error_pixels="<<maxerr(y,reference)*127.5<<" peak_kib="<<inference_peak<<std::endl;
    }
}
int main(int argc,char** argv){try{
    omp_set_dynamic(0);omp_set_num_threads(2);std::cout<<std::setprecision(9);
    check(OpenFHEParallelControls.GetMachineThreads()==2,"Launch with OMP_NUM_THREADS=2 for reproducible CPU limits");
    check(argc>=4,"Usage: xinet_ckks_naive plan|plain|verify|encrypted WEIGHTS OUTPUT [SAMPLE ...] [--stop=N]");
    std::string mode=argv[1];auto w=load(argv[2]);fs::path output=argv[3];check(!fs::exists(output),"Output already exists; select a new directory");fs::create_directories(output);
    std::string guard=mode=="encrypted"?"setup.json":mode=="plain"?"plaintext.json":mode=="verify"?"packing.jsonl":"plan.json";
    check(!fs::exists(output/guard),"Output already exists; select a new output directory");
    std::vector<std::string> samples;int stop=0;for(int i=4;i<argc;i++){std::string x=argv[i];if(x.rfind("--stop=",0)==0)stop=std::stoi(x.substr(7));else samples.push_back(x);}
    if(mode=="plain"){check(samples.size()==1,"Plaintext requires one sample");plaintext(w,load(samples[0]),output);return 0;}
    auto p=programs(graph(),w);
    if(mode=="plan")plan(p,output);
    else if(mode=="verify"){check(samples.size()==1,"Packing verification requires one sample");verify_packing(w,load(samples[0]),p,output);}
    else if(mode=="encrypted"){check(!samples.empty(),"Encrypted evaluation requires samples");check(stop>=0&&stop<=int(graph().size()),"Invalid stop layer");encrypted(w,samples,p,output,stop);}
    else throw std::runtime_error("Unknown mode");
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
