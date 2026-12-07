#include "evaluator.h"
using namespace abl;

int main(int argc,char** argv){try{
    check(argc>=5,"Usage: xinet_ablation plan|plain|verify|encrypted WEIGHTS SAMPLE OUTPUT [--bsgs=0|1 --delay=0|1 --herpn=0|1 --gain=0|1 --depth=N --cache=N --max-key-gib=N --scope=full|act32|body.0|LAYER]");
    Options c;std::string mode=argv[1];fs::path out=argv[4];
    for(int i=5;i<argc;i++){
        std::string arg=argv[i];auto eq=arg.find('=');check(eq!=std::string::npos,"Expected --key=value");auto k=arg.substr(0,eq),v=arg.substr(eq+1);
        if(k=="--scope")c.scope=v;
        else if(k=="--max-key-gib")c.max_key_gib=std::stod(v);
        else if(k=="--depth")c.depth=std::stoi(v);
        else if(k=="--cache")c.cache=std::stoi(v);
        else {check(v=="0"||v=="1","Boolean option must be 0 or 1");bool b=v=="1";
            if(k=="--bsgs")c.bsgs=b;else if(k=="--delay")c.delay=b;else if(k=="--herpn")c.herpn=b;else if(k=="--gain")c.gain=b;else throw std::runtime_error("Unknown option: "+k);}
    }
    check(c.cache>=0&&c.depth>0&&c.depth<=60&&c.max_key_gib>0,"Invalid resource options");
    check(mode=="plan"||mode=="plain"||mode=="verify"||mode=="encrypted","Unknown command");
    omp_set_dynamic(0);omp_set_num_threads(2);
    check(OpenFHEParallelControls.GetMachineThreads()==2,"Set OMP_NUM_THREADS=2");
    check(!fs::exists(out),"Output directory already exists");fs::create_directories(out);
    auto w=load(argv[2]);auto sample=load(argv[3]);configure_weights(w,c);auto s=scope(w,sample,c);
    auto start=Clock::now();auto p=programs(s.ops,w);double program_seconds=seconds(start);auto plan=schedule(s,p,c);
    Vec reference=plain(s,w,c);
    if(c.scope=="full")check(maxerr(reference,sample.at("h"+std::to_string(c.herpn)+"g"+std::to_string(c.gain)).data)<1e-8,"C++/PyTorch FP64 mismatch");
    if(mode=="plain"||mode=="verify"){
        write_raw(out/"plaintext.f64",reference);
        if(mode=="verify")verify(s,w,p,c,out);
        std::ofstream f(out/"validation.json");f<<std::setprecision(17)<<"{\"arm\":\""<<c.id()<<"\",\"scope\":\""<<c.scope<<"\",\"passed\":true,\"final_level\":"<<plan.level;
        if(c.scope=="full"){f<<",\"vs_canonical_fp64\":";error_json(f,reference,sample.at("h1g1").data);}f<<"}\n";return 0;
    }
    start=Clock::now();auto cc=make_context(c);double context_seconds=seconds(start);
    plan_json(out/"plan.json",plan,cc,c);
    std::cout<<"PLAN "<<c.id()<<" scope="<<c.scope<<" N="<<cc->GetRingDimension()<<" level="<<plan.level<<" key_gib_upper="<<key_gib(cc,plan.n.keys.size())<<std::endl;
    if(mode=="plan")return 0;
    check(plan.level<=c.depth,"Insufficient depth; plan saved");
    check(key_gib(cc,plan.n.keys.size())<=c.max_key_gib,"Estimated key memory exceeds budget; plan saved; do not infer measured latency");
    std::vector<int32_t> rotations(plan.n.keys.begin(),plan.n.keys.end());
    start=Clock::now();auto keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);
    if(!rotations.empty())cc->EvalRotateKeyGen(keys.secretKey,rotations);
    double key_seconds=seconds(start);long key_rss=rss_kib();
    std::cout<<"KEYGEN seconds="<<key_seconds<<" rss_kib="<<key_rss<<std::endl;
    start=Clock::now();Encrypted input;for(auto& v:pack(s.input,s.input_shape))input.push_back(cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(v)));
    double encrypt_seconds=seconds(start);
    Evaluator server(cc,w,p,c);std::ofstream trace(out/"layers.jsonl");trace<<std::setprecision(17);size_t layer=0;
    auto layer_start=Clock::now();auto evaluate_start=layer_start;
    auto result=network<Encrypted>(s.ops,std::move(input),[&](const Op& o,const Encrypted& x){return server.linear(o,x);},
        [&](const Op& o,const Encrypted& x){return server.polynomial(o,x);},
        [&](const Op& o,const Encrypted& x,const Encrypted& y){return server.add(o,x,y);},
        [&](const Op& o,const Encrypted& x){
            double elapsed=seconds(layer_start);
            check(x[0]->GetLevel()==uint32_t(plan.stages.at(layer++).level),"Runtime level differs from plan");
            for(auto& ct:x)check(ct->GetNoiseScaleDeg()==1&&ct->GetLevel()==x[0]->GetLevel(),"Output scale/level mismatch");
            trace<<"{\"stage\":\""<<o.name<<"\",\"seconds\":"<<elapsed<<",\"level\":"<<x[0]->GetLevel()<<",\"rss_kib\":"<<rss_kib()<<",\"peak_rss_kib\":"<<peak_kib()<<",\"cumulative_counts\":";stats_json(trace,server.n);trace<<"}\n";trace.flush();
            std::cout<<"LAYER "<<o.name<<" seconds="<<elapsed<<" level="<<x[0]->GetLevel()<<std::endl;layer_start=Clock::now();});
    double eval_seconds=seconds(evaluate_start);long inference_peak=peak_kib();
    start=Clock::now();Packed decoded;for(auto& ct:result){Plaintext d;cc->Decrypt(keys.secretKey,ct,&d);d->SetLength(SLOTS);decoded.push_back(d->GetRealPackedValue());}
    auto y=unpack(decoded,s.ops.back().out);double decrypt_seconds=seconds(start);write_raw(out/"decrypted.f64",y);
    const auto& n=server.n;const auto& expected=plan.n;
    bool counts_match=n.rotations==expected.rotations&&n.hoists==expected.hoists&&n.ctpt==expected.ctpt&&n.ctct==expected.ctct&&n.encodes==expected.encodes&&n.rescales==expected.rescales;
    double maximum=0,square=0;for(size_t i=0;i<y.size();i++){check(std::isfinite(y[i]),"Nonfinite decrypted output");double d=(y[i]-reference[i])*127.5;maximum=std::max(maximum,std::abs(d));square+=d*d;}
    bool precision=maximum<.1&&std::sqrt(square/y.size())<.01;
    std::ofstream m(out/"metrics.json");m<<std::setprecision(17)<<"{\"arm\":\""<<c.id()<<"\",\"scope\":\""<<c.scope<<"\",\"full_network\":"<<(c.scope=="full"?"true":"false")
        <<",\"threads\":2,\"context_seconds\":"<<context_seconds<<",\"keygen_seconds\":"<<key_seconds<<",\"key_rss_kib\":"<<key_rss<<",\"encryption_seconds\":"<<encrypt_seconds<<",\"decryption_seconds\":"<<decrypt_seconds
        <<",\"program_preparation_seconds\":"<<program_seconds<<",\"streamed_preparation_seconds\":"<<server.times.preparation<<",\"preparation_seconds\":"<<program_seconds+server.times.preparation
        <<",\"server_seconds\":"<<program_seconds+eval_seconds<<",\"online_segment_seconds\":"<<eval_seconds-server.times.preparation
        <<",\"rotation_seconds\":"<<server.times.rotation<<",\"multiply_seconds\":"<<server.times.multiply<<",\"rescale_seconds\":"<<server.times.rescale<<",\"addition_seconds\":"<<server.times.addition
        <<",\"peak_rss_kib\":"<<inference_peak<<",\"final_level\":"<<result[0]->GetLevel()<<",\"final_scale_degree\":"<<result[0]->GetNoiseScaleDeg()<<",\"bootstraps\":0,\"intermediate_decryptions\":0,\"counts\":";
    stats_json(m,n);m<<",\"counts_match_plan\":"<<(counts_match?"true":"false")<<",\"precision_pass\":"<<(precision?"true":"false")<<",\"vs_variant_fp64\":";error_json(m,y,reference);
    if(c.scope=="full"){m<<",\"vs_canonical_fp64\":";error_json(m,y,sample.at("h1g1").data);}m<<"}\n";m.close();
    check(counts_match,"Operation counts differ from static plan");check(precision,"Precision gate failed; measurements retained");return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
