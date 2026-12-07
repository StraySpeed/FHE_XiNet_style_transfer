#pragma once
#include "schedule.h"

namespace abl {
struct Times {double preparation=0,rotation=0,multiply=0,rescale=0,addition=0;};
struct Timer {double& target;Clock::time_point start=Clock::now();~Timer(){target+=seconds(start);}};

// No secret key is provided to this evaluator.
class Evaluator {
    CC cc;const Weights& w;const Programs& programs;Options c;
    CT rescale(CT x){
        Timer t{times.rescale};check(x->GetNoiseScaleDeg()==2,"Expected degree-two scale");
        cc->GetScheme()->ModReduceInternalInPlace(x,1);n.rescales++;
        check(x->GetNoiseScaleDeg()==1,"Rescale failed");return x;
    }
    template<class F> Plaintext encode(F make,const CT& at){
        Timer t{times.preparation};n.encodes++;return cc->MakeCKKSPackedPlaintext(make(),1,at->GetLevel());
    }
    CT multiply(const CT& x,const Plaintext& p){Timer t{times.multiply};n.ctpt++;return cc->EvalMult(x,p);}
    CT multiply(const CT& x,const CT& y){Timer t{times.multiply};n.ctct++;return cc->EvalMult(x,y);}
    void accumulate(CT& x,const CT& y){Timer t{times.addition};if(x)cc->EvalAddInPlace(x,y);else x=y;}
    CT add_plain(const CT& x,Plaintext p){Timer t{times.addition};return cc->EvalAdd(x,p);}
    CT rotate(const CT& x,int k){Timer t{times.rotation};n.rotations++;return cc->EvalRotate(x,k);}
    template<class F> CT scale(const CT& x,F make){auto p=encode(make,x);return rescale(multiply(x,p));}
    template<class F> CT shift(const CT& x,F make){auto p=encode(make,x);return add_plain(x,p);}
    Vec channel(const Op& o,int chunk,const std::function<double(int)>& f){
        Vec v(o.out.c);for(int i=0;i<o.out.c;i++)v[i]=f(i);return channel_values(v,o.out,chunk);
    }
public:
    Stats n;Times times;
    Evaluator(CC context,const Weights& weights,const Programs& p,Options options):cc(std::move(context)),w(weights),programs(p),c(options){}
    Encrypted linear(const Op& o,const Encrypted& input){
        const auto& p=programs.at(o.name);auto level=input[0]->GetLevel();
        using Digits=decltype(cc->EvalFastRotationPrecompute(input[0]));
        std::vector<Digits> digits(input.size());
        std::vector<std::map<int,CT>> cache(input.size());std::vector<std::list<int>> lru(input.size());
        auto source=[&](size_t i,int k)->CT{
            if(!k)return input[i];
            auto& slots=cache[i];auto it=slots.find(k);
            if(it!=slots.end()){lru[i].remove(k);lru[i].push_front(k);return it->second;}
            Timer t{times.rotation};
            if(!digits[i]){digits[i]=cc->EvalFastRotationPrecompute(input[i]);n.hoists++;}
            auto ct=cc->EvalFastRotation(input[i],k,cc->GetRingDimension()*2,digits[i]);n.rotations++;
            if(c.cache>0){slots[k]=ct;lru[i].push_front(k);if(int(lru[i].size())>c.cache){slots.erase(lru[i].back());lru[i].pop_back();}}
            return ct;
        };
        Encrypted output(p.blocks.size());
        for(size_t out=0;out<p.blocks.size();out++){
            for(auto& group:groups(p,out,c)){
                CT sum;
                for(auto& item:group.second){
                    auto x=source(item.input,item.baby);
                    auto pt=encode([&]{return p.diagonal(*item.terms,group.first);},x);
                    auto product=multiply(x,pt);
                    if(!c.delay)product=rescale(std::move(product));
                    accumulate(sum,product);
                }
                if(c.delay)sum=rescale(std::move(sum));
                if(group.first)sum=rotate(sum,group.first);
                accumulate(output[out],sum);
            }
            check(bool(output[out]),"Empty output block");
            if(o.kind==Kind::Conv)output[out]=shift(output[out],[&]{return channel_values(w.at(o.weight+".bias").data,o.out,out);});
            check(output[out]->GetLevel()==level+1,"Linear level mismatch");
            auto gn=gain_name(o);
            if(!c.gain&&!gn.empty())output[out]=scale(output[out],[&]{return channel(o,out,[&](int){return w.at(gn).data[0];});});
        }
        return output;
    }
    Encrypted polynomial(const Op& o,const Encrypted& input){
        Encrypted output(input.size());std::vector<Vec> q;
        if(!c.herpn){Timer t{times.preparation};for(int r=0;r<11;r++)q.push_back(row(w,o,r));}
        for(size_t i=0;i<input.size();i++){
            auto x=input[i];
            if(c.herpn){
                auto ax=scale(x,[&]{return channel_values(w.at(o.weight+".a").data,o.out,i);});
                ax=shift(ax,[&]{return channel_values(w.at(o.weight+".b").data,o.out,i);});
                auto y=rescale(multiply(ax,x));
                output[i]=shift(y,[&]{return channel_values(w.at(o.weight+".c").data,o.out,i);});
            }else{
                // Literal eval-mode HerPN modules. No encrypted BN statistics.
                // Scalar-only arithmetic (stddev inverses, constant h0) is public.
                auto h2=rescale(multiply(x,x));
                h2=shift(h2,[&]{return channel(o,i,[](int){return -1.;});});
                h2=scale(h2,[&]{return channel(o,i,[](int){return 1/std::sqrt(2.);});});
                auto h1=shift(x,[&]{return channel(o,i,[&](int j){return -q[1][j];});});
                h1=scale(h1,[&]{return channel(o,i,[&](int j){return 1/q[4][j];});});
                h1=scale(h1,[&]{return channel(o,i,[&](int j){return q[7][j];});});
                h2=shift(h2,[&]{return channel(o,i,[&](int j){return -q[2][j];});});
                h2=scale(h2,[&]{return channel(o,i,[&](int j){return 1/q[5][j];});});
                h2=scale(h2,[&]{return channel(o,i,[&](int j){return q[8][j];});});
                CT y;{Timer t{times.addition};y=cc->EvalAdd(h1,h2);}
                y=shift(y,[&]{return channel(o,i,[&](int j){return q[6][j]*(1-q[0][j])/q[3][j];});});
                y=scale(y,[&]{return channel(o,i,[&](int j){return q[9][j];});});
                output[i]=shift(y,[&]{return channel(o,i,[&](int j){return q[10][j];});});
            }
            check(output[i]->GetLevel()==x->GetLevel()+(c.herpn?2:5),"HerPN level mismatch");
        }
        return output;
    }
    Encrypted add(const Op&,const Encrypted& x,const Encrypted& y){
        Timer t{times.addition};check(x.size()==y.size(),"Add shape mismatch");Encrypted out(x.size());
        for(size_t i=0;i<x.size();i++)out[i]=cc->EvalAdd(x[i],y[i]);
        return out;
    }
};

inline Vec plain(const Scope& s,const Weights& w,const Options& c){
    auto one=[&](const Op& o,const Vec& x){return direct_op(o,w,x,{},c);};
    return network<Vec>(s.ops,s.input,one,one,[&](const Op& o,const Vec& x,const Vec& y){return direct_op(o,w,x,y,c);},[](const Op& o,const Vec& y){
        check(std::all_of(y.begin(),y.end(),[](double v){return std::isfinite(v);}),"Nonfinite plaintext at "+o.name);
    });
}
inline Packed packed(const Op& o,const Weights& w,const Programs& p,const Packed& x,const Packed& other,const Options& c){
    Packed y;
    if(o.kind==Kind::Add)return packed_add(x,other);
    if(o.kind==Kind::Poly){
        if(c.herpn)return packed_poly(o,w,x);
        std::vector<Vec> q;for(int r=0;r<11;r++)q.push_back(row(w,o,r));
        Layout l(o.out);y=Packed(x.size(),Vec(SLOTS));
        for(int ch=0;ch<o.out.c;ch++)for(int r=0;r<o.out.h;r++)for(int col=0;col<o.out.h;col++){
            int k=l.pos(ch,r,col);y[k/SLOTS][k%SLOTS]=herpn_value(x[k/SLOTS][k%SLOTS],q,ch);
        }
        return y;
    }
    if(c.bsgs)y=packed_linear(p.at(o.name),w,x);
    else{
        const auto& program=p.at(o.name);y=Packed(program.blocks.size(),Vec(SLOTS));
        for(size_t out=0;out<y.size();out++){
            for(size_t i=0;i<x.size();i++)for(auto& kv:program.blocks[out][i]){
                auto d=program.diagonal(kv.second),r=fx::rotate(x[i],kv.first);
                for(int k=0;k<SLOTS;k++)y[out][k]+=d[k]*r[k];
            }
            if(o.kind==Kind::Conv){auto b=channel_values(w.at(o.weight+".bias").data,o.out,out);for(int k=0;k<SLOTS;k++)y[out][k]+=b[k];}
        }
    }
    auto gn=gain_name(o);if(!c.gain&&!gn.empty())for(auto& ct:y)for(auto& v:ct)v*=w.at(gn).data[0];
    return y;
}
inline void verify(const Scope& s,const Weights& w,const Programs& programs,const Options& c,const fs::path& out){
    std::vector<Vec> values(s.ops.size()+1);std::vector<Packed> packed_values(s.ops.size()+1);
    values[0]=s.input;packed_values[0]=pack(s.input,s.input_shape);auto refs=uses(s.ops);
    std::ofstream report(out/"packing.jsonl");report<<std::setprecision(17);
    for(size_t i=0;i<s.ops.size();i++){
        const auto& o=s.ops[i];values[i+1]=direct_op(o,w,values[o.a],o.b>=0?values[o.b]:Vec{},c);
        packed_values[i+1]=packed(o,w,programs,packed_values[o.a],o.b>=0?packed_values[o.b]:Packed{},c);
        for(const auto& ct:packed_values[i+1])check(std::all_of(ct.begin(),ct.end(),[](double v){return std::isfinite(v);}),"Nonfinite packed output");
        double err=maxerr(unpack(packed_values[i+1],o.out),values[i+1]);
        report<<"{\"stage\":\""<<o.name<<"\",\"max_abs\":"<<err<<"}\n";report.flush();
        double scale=1;for(double x:values[i+1])scale=std::max(scale,std::abs(x));
        check(std::isfinite(err)&&err<=1e-9*scale,"Packing mismatch: "+o.name);
        if(--refs[o.a]==0){values[o.a].clear();packed_values[o.a].clear();}
        if(o.b>=0&&--refs[o.b]==0){values[o.b].clear();packed_values[o.b].clear();}
    }
    write_raw(out/"packed.f64",unpack(packed_values.back(),s.ops.back().out));
}
}
