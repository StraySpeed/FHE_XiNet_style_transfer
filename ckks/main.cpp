#include "io.h"
#include "optimized.h"

void micro(const Programs& plans,const fs::path& out){
    auto cc=context();fxopt::Encoder encoder(cc);auto ops=graph();std::vector<unsigned> levels(ops.size()+1);
    double standard_encoding=0,fast_encoding=0;int tested=0;
    // Verify representative real weight diagonals at every linear layer's level.
    for(size_t i=0;i<ops.size();i++){
        const auto& o=ops[i];auto level=levels[o.a];
        levels[i+1]=o.kind==Kind::Poly?level+2:o.kind==Kind::Add?std::max(level,levels[o.b]):level+1;
        if(o.kind==Kind::Poly||o.kind==Kind::Add)continue;
        const auto& p=plans.at(o.name);int k=0;
        for(auto& row:p.blocks)for(auto& block:row)for(auto& d:block){
            if(k++%37!=0)continue;
            auto value=p.diagonal(d.second,bsgs(d.first).second);
            // Warm first, then measure paired encoders on identical data.
            if(tested==0){cc->MakeCKKSPackedPlaintext(value,1,level);encoder.encode(value,level);}
            auto t=Clock::now();auto a=cc->MakeCKKSPackedPlaintext(value,1,level);standard_encoding+=seconds(t);
            t=Clock::now();auto b=encoder.encode(value,level);fast_encoding+=seconds(t);
            check(a->GetElement<DCRTPoly>()==b->GetElement<DCRTPoly>(),"Fast encoder differs in RNS coefficients: "+o.name);
            check(a->GetScalingFactor()==b->GetScalingFactor()&&a->GetLevel()==b->GetLevel(),"Encoding metadata mismatch");tested++;
        }
        std::cout<<"ENCODER verified "<<o.name<<" level="<<level<<std::endl;
    }
    auto keys=cc->KeyGen();double ordinary=0,fused=0;int fma_tests=0;
    for(unsigned level:{0u,9u,23u,28u}){
        Vec x(SLOTS),v(SLOTS);for(int j=0;j<SLOTS;j++){x[j]=std::sin(j*.02)*.25;v[j]=std::cos(j*.03)*.17;}
        auto ct=cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(x,1,level));
        auto pt=cc->MakeCKKSPackedPlaintext(v,1,level);auto opt=encoder.encode(v,level);
        CT a,b;auto t=Clock::now();
        for(int j=0;j<8;j++){auto prod=cc->EvalMult(ct,pt);if(a)cc->EvalAddInPlace(a,prod);else a=std::move(prod);}ordinary+=seconds(t);
        t=Clock::now();for(int j=0;j<8;j++)fxopt::multiply_add(cc,b,ct,opt);fused+=seconds(t);
        check(a->GetElements()==b->GetElements(),"FMA differs in ciphertext RNS coefficients");
        check(a->GetLevel()==b->GetLevel()&&a->GetScalingFactor()==b->GetScalingFactor()&&a->GetNoiseScaleDeg()==b->GetNoiseScaleDeg(),"FMA metadata differs");
        ++fma_tests;std::cout<<"FMA verified level="<<level<<std::endl;
    }
    std::ofstream f(out/"micro.json");f<<std::setprecision(17)<<"{\"encoder_bit_exact_cases\":"<<tested<<",\"standard_encoding_seconds\":"<<standard_encoding<<",\"parallel_encoding_seconds\":"<<fast_encoding
      <<",\"fma_bit_exact_cases\":"<<fma_tests<<",\"standard_multiply_add_seconds\":"<<ordinary<<",\"fused_multiply_add_seconds\":"<<fused<<"}\n";
}

void run_optimized(const Weights& w,const Programs& p,const std::vector<std::string>& paths,const fs::path& out,bool fast){
    auto t=Clock::now();auto cc=context();auto context_time=seconds(t);
    auto rotations=all_rotations(p);std::vector<int32_t> indices(rotations.begin(),rotations.end());
    t=Clock::now();auto keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);cc->EvalRotateKeyGen(keys.secretKey,indices);auto key_time=seconds(t);
    std::ofstream setup(out/"setup.json");setup<<std::setprecision(17)<<"{\"context_seconds\":"<<context_time<<",\"keygen_seconds\":"<<key_time<<",\"rotation_keys\":"<<indices.size()<<",\"peak_rss_kib\":"<<peak_kib()<<",\"fast_encoder\":"<<(fast?"true":"false")<<"}\n";setup.close();
    std::cout<<"SETUP keys_seconds="<<key_time<<" rss_kib="<<rss_kib()<<std::endl;
    for(const auto& path:paths){
        auto sample=load(path);auto name=fs::path(path).stem().string();auto dir=out/name;fs::create_directories(dir);
        t=Clock::now();auto px=pack(sample.at("input").data,{3,128});Encrypted input;
        for(auto& x:px)input.push_back(cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(x)));
        auto encryption_time=seconds(t);fxopt::Server server(cc,w,p,fast);
        std::ofstream trace(dir/"layers.jsonl");trace<<std::setprecision(17);auto start=Clock::now(),layer_start=start;
        auto output=network<Encrypted>(graph(),std::move(input),[&](const Op& o,const Encrypted& a){return server.linear(o,a);},[&](const Op& o,const Encrypted& a){return server.polynomial(o,a);},
          [&](const Op& o,const Encrypted& a,const Encrypted& b){return server.add(o,a,b);},
          [&](const Op& o,const Encrypted& a){double elapsed=seconds(layer_start);layer_start=Clock::now();trace<<"{\"layer\":\""<<o.name<<"\",\"seconds\":"<<elapsed<<",\"level\":"<<a[0]->GetLevel()<<",\"scale_degree\":"<<a[0]->GetNoiseScaleDeg()<<",\"ciphertexts\":"<<a.size()<<",\"rss_kib\":"<<rss_kib()<<",\"peak_rss_kib\":"<<peak_kib()<<"}\n";trace.flush();std::cout<<"LAYER "<<name<<" "<<o.name<<" seconds="<<elapsed<<" level="<<a[0]->GetLevel()<<std::endl;});
        auto server_time=seconds(start);auto peak=peak_kib();t=Clock::now();Packed result;
        for(auto& x:output){Plaintext d;cc->Decrypt(keys.secretKey,x,&d);d->SetLength(SLOTS);result.push_back(d->GetRealPackedValue());}
        auto y=unpack(result,{3,128});auto decrypt_time=seconds(t);write_raw(dir/"decrypted.f64",y);
        auto n=server.total();auto z=server.profile;std::ofstream f(dir/"metrics.json");f<<std::setprecision(17);
        f<<"{\"full_network\":true,\"input\":\""<<name<<"\",\"threads\":2,\"fast_encoder\":"<<(fast?"true":"false")<<",\"encryption_seconds\":"<<encryption_time<<",\"server_seconds\":"<<server_time<<",\"decryption_seconds\":"<<decrypt_time
         <<",\"peak_rss_kib\":"<<peak<<",\"final_level\":"<<output[0]->GetLevel()<<",\"final_scale_degree\":"<<output[0]->GetNoiseScaleDeg()<<",\"final_ciphertexts\":"<<output.size()
         <<",\"intermediate_decryptions\":0,\"bootstraps\":0,\"rotations\":"<<n.rotate<<",\"ct_pt_multiplications\":"<<n.ctpt<<",\"ct_ct_multiplications\":"<<n.ctct<<",\"plaintext_encodes\":"<<n.encode<<",\"rescale_calls\":"<<n.rescale
         <<",\"linear_profile_seconds\":{\"diagonal\":"<<z.diagonal<<",\"encoding\":"<<z.encode<<",\"multiply_add\":"<<z.multiply_add<<",\"rotations_and_giant_add\":"<<z.rotations<<",\"rescale\":"<<z.rescale<<",\"bias\":"<<z.bias<<"},\"vs_fp64\":";
        error_json(f,y,sample.at("pytorch_fp64").data);f<<",\"vs_pytorch_fp32\":";error_json(f,y,sample.at("pytorch_fp32").data);f<<"}\n";
        std::cout<<"DONE "<<name<<" seconds="<<server_time<<" max_error_pixels="<<maxerr(y,sample.at("pytorch_fp32").data)*127.5<<" peak_kib="<<peak<<std::endl;
    }
}

int main(int argc,char** argv){try{
    omp_set_dynamic(0);omp_set_num_threads(2);std::cout<<std::setprecision(9);
    check(OpenFHEParallelControls.GetMachineThreads()==2,"Launch with OMP_NUM_THREADS=2");
    check(argc>=4,"Usage: xinet_ckks micro|encrypted|fused WEIGHTS NEW_OUTPUT [SAMPLE ...]");
    std::string mode=argv[1];auto w=load(argv[2]);auto p=programs(graph(),w);fs::path out=argv[3];
    check(!fs::exists(out),"Output directory already exists");fs::create_directories(out);
    if(mode=="micro")micro(p,out);
    else{check(mode=="encrypted"||mode=="fused","Unknown mode");check(argc>=5,"No inputs");std::vector<std::string> paths;for(int i=4;i<argc;i++)paths.emplace_back(argv[i]);run_optimized(w,p,paths,out,mode=="encrypted");}
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
