#pragma once
// Read-only reuse: model topology, packing, binary I/O and OpenFHE types.
#include "../../ckks/io.h"
#include <list>

namespace abl {
struct Options {
    bool bsgs=true, delay=true, herpn=true, gain=true;
    int depth=51, cache=64;
    double max_key_gib=12;
    std::string scope="full";
    std::string id()const{return "B"+std::to_string(bsgs)+"D"+std::to_string(delay)+"H"+std::to_string(herpn)+"G"+std::to_string(gain);}
};
inline std::pair<int,int> split(int k,const Options& c){return c.bsgs?fx::bsgs(k):std::make_pair(k,0);}
struct Work {size_t input;int baby;const std::vector<Term>* terms;};
inline auto groups(const Program& p,size_t output,const Options& c){
    std::map<int,std::vector<Work>> g;
    for(size_t i=0;i<p.blocks[output].size();i++)for(auto& kv:p.blocks[output][i]){
        auto [b,s]=split(kv.first,c);g[s].push_back({i,b,&kv.second});
    }
    return g;
}
inline std::string gain_name(const Op& o){
    if(o.kind==Kind::Conv && o.name.rfind("body.",0)==0 && o.name.find(".conv2")!=std::string::npos)
        return o.name.substr(0,o.name.size()-6)+".gain";
    return "";
}
inline void configure_weights(Weights& w,const Options& c){
    if(c.gain)for(int i=0;i<3;i++){
        auto name="body."+std::to_string(i);double g=w.at(name+".gain").data.at(0);
        for(auto suffix:{".conv2.weight",".conv2.bias"})for(auto& x:w.at(name+suffix).data)x*=g;
    }
}
inline Vec row(const Weights& w,const Op& o,int r){
    const auto& t=w.at(o.weight+".herpn");
    check(t.shape==std::vector<uint32_t>({11,uint32_t(o.out.c)}),"Invalid raw HerPN shape");
    return Vec(t.data.begin()+r*o.out.c,t.data.begin()+(r+1)*o.out.c);
}
inline double herpn_value(double x,const std::vector<Vec>& q,int ch){
    const double h0=(1-q[0][ch])/q[3][ch];
    const double h1=(x-q[1][ch])/q[4][ch];
    const double h2=((x*x-1)/std::sqrt(2.)-q[2][ch])/q[5][ch];
    return q[9][ch]*(q[6][ch]*h0+q[7][ch]*h1+q[8][ch]*h2)+q[10][ch];
}
inline Vec direct_op(const Op& o,const Weights& w,const Vec& x,const Vec& other,const Options& c){
    Vec y;
    if(o.kind==Kind::Poly&&!c.herpn){
        std::vector<Vec> q;for(int r=0;r<11;r++)q.push_back(row(w,o,r));y.resize(x.size());
        for(int ch=0;ch<o.out.c;ch++)for(int j=0;j<o.out.h*o.out.h;j++){
            int k=ch*o.out.h*o.out.h+j;y[k]=herpn_value(x[k],q,ch);
        }
    }else y=direct(o,w,x,other);
    auto gn=gain_name(o);if(!c.gain&&!gn.empty())for(auto& v:y)v*=w.at(gn).data.at(0);
    return y;
}
struct Scope {std::vector<Op> ops;Shape input_shape;Vec input;};
inline Scope scope(const Weights& w,const Weights& sample,const Options& c){
    auto ops=graph();const auto& x=sample.at("input").data;
    check(sample.at("input").shape==std::vector<uint32_t>({3,128,128}),"Expected 128x128 input");
    if(c.scope=="full")return {ops,{3,128},x};
    // Obtain representative plaintext activation inputs; outside encrypted timers.
    std::vector<Vec> values(ops.size()+1);values[0]=x;
    for(size_t i=0;i<ops.size();i++){
        const auto& o=ops[i];
        if(o.name==c.scope || (c.scope=="body.0"&&o.name=="body.0.conv1")){
            auto first=o;first.a=0;first.b=-1;
            if(c.scope=="body.0"){
                std::vector<Op> sub{first,ops[i+1],ops[i+2],ops[i+3]};
                sub[1].a=1;sub[2].a=2;sub[3].a=3;sub[3].b=0;
                return {sub,o.in,values[o.a]};
            }
            check(o.kind!=Kind::Add,"Standalone add scope is unsupported");
            return {{first},o.in,values[o.a]};
        }
        values[i+1]=direct_op(o,w,values[o.a],o.b>=0?values[o.b]:Vec{},c);
    }
    throw std::runtime_error("Unknown scope: "+c.scope);
}
struct Stats {
    uint64_t rotations=0,hoists=0,ctpt=0,ctct=0,rescales=0,encodes=0;
    std::set<int> keys;
    Stats& operator+=(const Stats& s){rotations+=s.rotations;hoists+=s.hoists;ctpt+=s.ctpt;ctct+=s.ctct;rescales+=s.rescales;encodes+=s.encodes;keys.insert(s.keys.begin(),s.keys.end());return *this;}
};
inline void stats_json(std::ostream& o,const Stats& s){
    o<<"{\"rotations\":"<<s.rotations<<",\"hoists\":"<<s.hoists<<",\"ctpt\":"<<s.ctpt<<",\"ctct\":"<<s.ctct<<",\"rescale\":"<<s.rescales<<",\"encodes\":"<<s.encodes<<"}";
}
struct Stage {std::string name;int level;Stats n;};
struct Plan {std::vector<Stage> stages;Stats n;int level=0;};
inline Plan schedule(const Scope& scope,const Programs& programs,const Options& c){
    Plan result;std::vector<int> levels(scope.ops.size()+1);
    for(size_t index=0;index<scope.ops.size();index++){
        const auto& o=scope.ops[index];Stats n;int level=levels[o.a];
        int chunks=Layout(o.out).chunks();
        if(o.kind==Kind::Add)level=std::max(level,levels[o.b]);
        else if(o.kind==Kind::Poly){
            level+=c.herpn?2:5;n.ctct=chunks;n.ctpt=chunks*(c.herpn?1:6);
            n.rescales=chunks*(c.herpn?2:7);n.encodes=chunks*(c.herpn?3:11);
        }else{
            level++;const auto& p=programs.at(o.name);
            std::vector<std::list<int>> caches(Layout(o.in).chunks());
            std::set<int> hoisted;
            for(size_t output=0;output<p.blocks.size();output++)for(auto& g:groups(p,output,c)){
                for(auto& t:g.second){
                    if(t.baby){
                        n.keys.insert(t.baby);auto& cache=caches[t.input];
                        auto it=std::find(cache.begin(),cache.end(),t.baby);
                        if(it==cache.end()){n.rotations++;hoisted.insert(t.input);}
                        else cache.erase(it);
                        cache.push_front(t.baby);if(int(cache.size())>c.cache)cache.pop_back();
                    }
                    n.ctpt++;n.encodes++;if(!c.delay)n.rescales++;
                }
                if(c.delay)n.rescales++;
                if(g.first){n.rotations++;n.keys.insert(g.first);}
            }
            n.hoists=hoisted.size();if(o.kind==Kind::Conv)n.encodes+=chunks;
            if(!c.gain&&!gain_name(o).empty()){level++;n.ctpt+=chunks;n.rescales+=chunks;n.encodes+=chunks;}
        }
        levels[index+1]=level;result.stages.push_back({o.name,level,n});result.n+=n;
    }
    result.level=levels.back();return result;
}
inline CC make_context(const Options& c){
    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(c.depth);p.SetScalingModSize(40);p.SetFirstModSize(60);
    p.SetBatchSize(SLOTS);p.SetSecurityLevel(HEStd_128_classic);
    p.SetSecretKeyDist(UNIFORM_TERNARY);p.SetKeySwitchTechnique(HYBRID);
    p.SetNumLargeDigits(3);p.SetScalingTechnique(FLEXIBLEAUTO);
    // At shallow micro depths enforce sufficient capacity. Deeper chains let
    // OpenFHE choose a larger ring at HEStd_128_classic; retain 32768 sparse slots.
    if(c.depth<=30)p.SetRingDim(65536);
    auto cc=GenCryptoContext(p);
    check(cc->GetRingDimension()/2>=SLOTS,"Insufficient slot capacity");
    cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);
    return cc;
}
inline double key_gib(const CC& cc,size_t rotations){
    auto cp=std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
    size_t limbs=cp->GetElementParams()->GetParams().size()+cp->GetParamsP()->GetParams().size();
    return (rotations+1.)*2*3*limbs*cc->GetRingDimension()*8/std::pow(1024.,3);
}
inline void plan_json(const fs::path& path,const Plan& p,const CC& cc,const Options& c){
    auto cp=std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
    std::ofstream o(path);o<<std::setprecision(17)<<"{\"arm\":\""<<c.id()<<"\",\"scope\":\""<<c.scope<<"\",\"depth_budget\":"<<c.depth<<",\"final_level\":"<<p.level
        <<",\"ring_dimension\":"<<cc->GetRingDimension()<<",\"slots\":"<<SLOTS<<",\"security\":\"HEStd_128_classic\",\"scale_bits\":40,\"first_modulus_bits\":60,\"digits\":3,\"scaling\":\"FLEXIBLEAUTO\",\"rotation_cache_per_input\":"<<c.cache
        <<",\"estimated_key_gib_upper\":"<<key_gib(cc,p.n.keys.size())<<",\"key_memory_limit_gib\":"<<c.max_key_gib<<",\"depth_ok\":"<<(p.level<=c.depth?"true":"false")
        <<",\"key_budget_ok\":"<<(key_gib(cc,p.n.keys.size())<=c.max_key_gib?"true":"false")<<",\"Q\":[";
    bool first=true;for(auto& q:cp->GetElementParams()->GetParams()){if(!first)o<<',';first=false;o<<'"'<<q->GetModulus()<<'"';}
    o<<"],\"P\":[";first=true;for(auto& q:cp->GetParamsP()->GetParams()){if(!first)o<<',';first=false;o<<'"'<<q->GetModulus()<<'"';}
    o<<"],\"rotation_indices\":[";first=true;for(int k:p.n.keys){if(!first)o<<',';first=false;o<<k;}
    o<<"],\"counts\":";stats_json(o,p.n);o<<",\"stages\":[";first=true;
    for(auto& s:p.stages){if(!first)o<<',';first=false;o<<"{\"name\":\""<<s.name<<"\",\"level\":"<<s.level<<",\"counts\":";stats_json(o,s.n);o<<'}';}o<<"]}\n";
}
}
