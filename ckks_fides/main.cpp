#include "streamed.h"
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace fs=std::filesystem;
using fx::Vec;
using fx::check;
using fx::Clock;
using fx::seconds;

void raw(const fs::path& path,const Vec& v){std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(double));check(bool(f),"Cannot write output");}
void error_json(std::ostream& f,const Vec& y,const Vec& ref){
    check(y.size()==ref.size(),"Output size mismatch");double maximum=0,square=0,absolute=0;
    for(size_t j=0;j<y.size();j++){check(std::isfinite(y[j]),"Nonfinite output");double d=std::abs(y[j]-ref[j]);maximum=std::max(maximum,d);square+=d*d;absolute+=d;}
    f<<"{\"max_abs_pixels\":"<<127.5*maximum<<",\"rmse_pixels\":"<<127.5*std::sqrt(square/y.size())<<",\"mae_pixels\":"<<127.5*absolute/y.size()<<"}";
}
void config(fxgpu::Backend& b,const fs::path& out){
    auto c=b.cpu_context();auto p=std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(c->GetCryptoParameters());
    std::ofstream f(out/"context.json");f<<std::setprecision(17);
    f<<"{\"backend\":\""<<b.name<<"\",\"openfhe_version\":\""<<FX_OPENFHE_VERSION<<"\",\"ring_dimension\":"<<c->GetRingDimension()
     <<",\"slots\":32768,\"depth_budget\":30,\"scale_bits\":40,\"first_modulus_bits\":60,\"security\":\"HEStd_128_classic\",\"secret\":\"UNIFORM_TERNARY\",\"scaling\":\"FLEXIBLEAUTO\",\"key_switch\":\"HYBRID\",\"large_digits\":3,\"Q\":[";
    bool first=true;for(auto& q:p->GetElementParams()->GetParams()){if(!first)f<<',';first=false;f<<'"'<<q->GetModulus()<<'"';}
    f<<"],\"P\":[";first=true;for(auto& q:p->GetParamsP()->GetParams()){if(!first)f<<',';first=false;f<<'"'<<q->GetModulus()<<'"';}f<<"]}\n";
}

void micro(fxgpu::Backend& b,const fs::path& out){
    b.setup({1,128});config(b,out);std::ofstream f(out/"micro.jsonl");f<<std::setprecision(17);
    for(unsigned level:{0u,9u,23u,27u}){
        Vec x(fx::SLOTS),v(fx::SLOTS);for(int i=0;i<fx::SLOTS;i++){x[i]=.2*std::sin(i*.02);v[i]=.3*std::cos(i*.03);}
        auto a=b.encrypt(x,level);b.upload(a);auto p=b.encode(v,level);b.upload(p);
        auto rotations=b.fast_rotations(a,{1,128});auto rot=rotations[1];auto product=b.mult(a,p);b.rescale(product);
        auto square=b.mult(a,a);b.rescale(square);auto bias=b.encode(v,level+1);b.upload(bias);b.add_plain(product,bias);
        auto higher=b.encrypt(v,28);b.upload(higher);auto skip=b.add(a,higher);
        auto horner=b.mult(product,a);b.rescale(horner);auto c=b.encode(v,level+2);b.upload(c);b.add_plain(horner,c);
        fxgpu::CT accumulated;b.madd(accumulated,a,p);b.madd(accumulated,a,p);b.rescale(accumulated);b.sync();
        Vec er=fx::rotate(x,128),ep(x.size()),es(x.size()),ea(x.size()),eh(x.size()),em(x.size());
        for(size_t i=0;i<x.size();i++){ep[i]=x[i]*v[i]+v[i];es[i]=x[i]*x[i];ea[i]=x[i]+v[i];eh[i]=ep[i]*x[i]+v[i];em[i]=2*x[i]*v[i];}
        int test=0;const char* tests[]={"rotation128","rotation1","ctpt_bias","square","far_skip","horner","multiply_add"};
        for(auto item:{std::make_pair(rot,er),std::make_pair(rotations[0],fx::rotate(x,1)),std::make_pair(product,ep),std::make_pair(square,es),std::make_pair(skip,ea),std::make_pair(horner,eh),std::make_pair(accumulated,em)}){
            auto ct=item.first;b.download(ct);auto y=b.decrypt(ct);double e=fx::maxerr(y,item.second);
            f<<"{\"operation\":\""<<tests[test]<<"\",\"input_level\":"<<level<<",\"output_level\":"<<ct->GetLevel()<<",\"max_abs_normalized\":"<<e<<"}\n";f.flush();
            std::cout<<"MICRO "<<tests[test]<<" level="<<level<<" error="<<e<<std::endl;
            check(std::all_of(y.begin(),y.end(),[](double v){return std::isfinite(v);}),"Nonfinite micro output");
            // The existing 40-bit scale / depth-30 context has key-switch noise
            // near 1e-5 at level zero. Full-image acceptance is checked separately.
            check(e<1e-4,"Micro numerical check failed: "+std::string(tests[test])+" at level "+std::to_string(level));test++;
        }
        std::cout<<"MICRO level="<<level<<" passed"<<std::endl;
    }
}

void run(fxgpu::Backend& b,const fx::Weights& w,const fx::Programs& plans,const std::vector<std::string>& samples,const fs::path& out,size_t tile,int stop){
    std::set<int> r;for(auto& [name,p]:plans){auto k=p.rotations();r.insert(k.begin(),k.end());}
    std::vector<int32_t> rotations(r.begin(),r.end());auto t=Clock::now();b.setup(rotations);double setup=seconds(t);config(b,out);
    std::ofstream setup_file(out/"setup.json");setup_file<<std::setprecision(17)<<"{\"keygen_and_device_setup_seconds\":"<<setup<<",\"rotation_keys\":"<<rotations.size()<<",\"peak_rss_kib\":"<<fx::peak_kib()<<",\"device_initial_used_bytes\":"<<b.device_initial_used<<",\"device_peak_used_bytes\":"<<b.device_peak_used<<"}\n";setup_file.close();
    std::cout<<"SETUP keys="<<rotations.size()<<" seconds="<<setup<<" rss_kib="<<fx::rss_kib()<<std::endl;
    for(auto& path:samples){
        auto sample=fx::load(path);auto name=fs::path(path).stem().string();auto dir=out/name;fs::create_directories(dir);
        fxgpu::Encrypted input;auto packed=fx::pack(sample.at("input").data,{3,128});t=Clock::now();
        for(auto& x:packed)input.push_back(b.encrypt(x));
        b.sync();double encrypt=seconds(t);
        fxgpu::Server server(b,w,plans,tile);std::ofstream trace(dir/"layers.jsonl");trace<<std::setprecision(17);
        auto start=Clock::now();server.meter.phase("input_upload",[&]{for(auto& c:input)b.upload(c);});
        auto layer_start=Clock::now();double previous_prepare=0;auto ops=fx::graph();if(stop>0)ops.resize(stop);
        auto result=fx::network<fxgpu::Encrypted>(ops,std::move(input),
            [&](const fx::Op& o,const fxgpu::Encrypted& a){return server.linear(o,a);},
            [&](const fx::Op& o,const fxgpu::Encrypted& a){return server.polynomial(o,a);},
            [&](const fx::Op& o,const fxgpu::Encrypted& a,const fxgpu::Encrypted& c){return server.add(o,a,c);},
            [&](const fx::Op& o,const fxgpu::Encrypted& a){
                b.sync();double wall=seconds(layer_start),prep=server.meter.preparation-previous_prepare;b.sample_memory();
                trace<<"{\"layer\":\""<<o.name<<"\",\"wall_seconds\":"<<wall<<",\"preparation_seconds\":"<<prep<<",\"online_segment_seconds\":"<<wall-prep
                     <<",\"level\":"<<a[0]->GetLevel()<<",\"scale_degree\":"<<a[0]->GetNoiseScaleDeg()<<",\"ciphertexts\":"<<a.size()
                     <<",\"rss_kib\":"<<fx::rss_kib()<<",\"peak_rss_kib\":"<<fx::peak_kib()<<",\"device_peak_used_bytes\":"<<b.device_peak_used<<"}\n";trace.flush();
                std::cout<<"LAYER "<<name<<" "<<o.name<<" online="<<wall-prep<<" prepare="<<prep<<" level="<<a[0]->GetLevel()<<std::endl;
                previous_prepare=server.meter.preparation;layer_start=Clock::now();
            });
        unsigned final_level=result[0]->GetLevel(),degree=result[0]->GetNoiseScaleDeg();
        server.meter.phase("output_download",[&]{for(auto& c:result)b.download(c);});
        double wall=seconds(start),online=wall-server.meter.preparation;auto memory=fx::peak_kib();
        t=Clock::now();fx::Packed output;for(auto& c:result)output.push_back(b.decrypt(c));auto y=fx::unpack(output,ops.back().out);double decrypt=seconds(t);
        raw(dir/"decrypted.f64",y);Vec ref;
        if(stop){auto one=[&](const fx::Op& o,const Vec& a){return fx::direct(o,w,a);};ref=fx::network<Vec>(ops,sample.at("input").data,one,one,[&](const fx::Op& o,const Vec& a,const Vec& c){return fx::direct(o,w,a,c);},[](const fx::Op&,const Vec&){});}
        else ref=sample.at("pytorch_fp64").data;
        check(fx::maxerr(y,ref)*127.5<.1,"Output error exceeds 0.1 pixels");
        auto n=server.counts;std::ofstream f(dir/"metrics.json");f<<std::setprecision(17);
        f<<"{\"backend\":\""<<b.name<<"\",\"input\":\""<<name<<"\",\"full_network\":"<<(stop?"false":"true")
         <<",\"timing_mode\":\"segmented_preencoding_emulation_not_continuous_service_latency\",\"persistent_weight_cache_bytes\":0,\"threads\":2,\"bsgs_width\":128,\"tile_limit\":"<<tile
         <<",\"maximum_prepared_plaintexts\":"<<server.maximum_prepared_plaintexts<<",\"encryption_seconds\":"<<encrypt<<",\"preparation_seconds\":"<<server.meter.preparation
         <<",\"server_wall_seconds\":"<<wall<<",\"online_segment_seconds\":"<<online<<",\"decryption_seconds\":"<<decrypt
         <<",\"peak_rss_kib\":"<<memory<<",\"device_peak_used_bytes\":"<<b.device_peak_used<<",\"device_initial_used_bytes\":"<<b.device_initial_used<<",\"device_total_bytes\":"<<b.device_total
         <<",\"final_level\":"<<final_level<<",\"final_scale_degree\":"<<degree<<",\"final_ciphertexts\":"<<result.size()
         <<",\"intermediate_decryptions\":0,\"bootstraps\":0,\"rotations\":"<<n.rotate<<",\"ct_pt_multiplications\":"<<n.ctpt<<",\"ct_ct_multiplications\":"<<n.ctct<<",\"plaintext_encodes\":"<<n.encode<<",\"rescale_calls\":"<<n.rescale
         <<",\"phase_seconds\":{";bool first=true;for(auto& [key,value]:server.meter.operations){if(!first)f<<',';first=false;f<<'"'<<key<<"\":"<<value;}f<<"},\"vs_fp64\":";error_json(f,y,ref);
        if(!stop){f<<",\"vs_pytorch_fp32\":";error_json(f,y,sample.at("pytorch_fp32").data);}f<<"}\n";f.close();
        std::cout<<"DONE "<<name<<" online="<<online<<" prepare="<<server.meter.preparation<<" wall="<<wall<<" max_error_pixels="<<fx::maxerr(y,ref)*127.5<<std::endl;
    }
}

int main(int argc,char** argv){try{
    omp_set_dynamic(0);omp_set_num_threads(2);std::cout<<std::setprecision(9);
    check(argc>=4,"Usage: micro|run WEIGHTS NEW_OUTPUT [SAMPLES] [--tile=8] [--stop=N]");
    std::string mode=argv[1];auto weights=fx::load(argv[2]);fs::path out=argv[3];check(!fs::exists(out),"Output exists; choose a new directory");
    std::vector<std::string> samples;size_t tile=8;int stop=0;
    for(int i=4;i<argc;i++){std::string x=argv[i];if(x.rfind("--tile=",0)==0)tile=std::stoul(x.substr(7));else if(x.rfind("--stop=",0)==0)stop=std::stoi(x.substr(7));else samples.push_back(x);}
    check(stop>=0&&stop<=28,"Invalid stop");fs::create_directories(out);fxgpu::Backend backend;
    if(mode=="micro")micro(backend,out);
    else if(mode=="run"){check(!samples.empty(),"No samples");auto plans=fx::programs(fx::graph(),weights);run(backend,weights,plans,samples,out,tile,stop);}
    else throw std::runtime_error("Unknown mode");
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
