#pragma once
#include "openfhe.h"
#include "packing.h"
#include <chrono>
#include <iostream>
#include <sys/resource.h>

namespace fx {
using Clock=std::chrono::steady_clock;
inline double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
inline long peak_kib(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_maxrss;}
inline long rss_kib(){std::ifstream in("/proc/self/status");std::string key;while(in>>key){if(key=="VmRSS:"){long n;in>>n;return n;}std::string rest;std::getline(in,rest);}return 0;}
using CC=lbcrypto::CryptoContext<lbcrypto::DCRTPoly>;
using CT=lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using Encrypted=std::vector<CT>;
struct Counts{uint64_t rotate=0,ctpt=0,ctct=0,encode=0,rescale=0;};
inline CC context(){
    using namespace lbcrypto;
    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(30);p.SetScalingModSize(40);p.SetFirstModSize(60);
    p.SetBatchSize(SLOTS);p.SetSecurityLevel(HEStd_128_classic);
    p.SetSecretKeyDist(UNIFORM_TERNARY);p.SetKeySwitchTechnique(HYBRID);
    p.SetNumLargeDigits(3);p.SetScalingTechnique(FLEXIBLEAUTO);
    auto cc=GenCryptoContext(p);
    cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);
    check(cc->GetRingDimension()/2==SLOTS,"Unexpected ring dimension: revalidate layout/security parameters");
    return cc;
}
// Server receives the public model and evaluation keys, never the secret key.
class Server{
    CC cc;
    const Weights& w;
    const Programs& programs;
    CT normalized(CT x){
        check(x->GetNoiseScaleDeg()==2,"Expected degree-two scale before rescale");
        cc->GetScheme()->ModReduceInternalInPlace(x,1);counts.rescale++;
        check(x->GetNoiseScaleDeg()==1,"Rescale did not normalize scale");return x;
    }
    lbcrypto::Plaintext plain(const Vec& x,const CT& ct){counts.encode++;return cc->MakeCKKSPackedPlaintext(x,1,ct->GetLevel());}
public:
    Counts counts;
    Server(CC c,const Weights& weights,const Programs& p):cc(std::move(c)),w(weights),programs(p){}
    Encrypted linear(const Op& op,const Encrypted& input){
        const auto& p=programs.at(op.name);uint32_t level=input[0]->GetLevel();
        std::vector<std::map<int,CT>> baby(input.size());
        for(size_t i=0;i<input.size();i++){
            check(input[i]->GetNoiseScaleDeg()==1&&input[i]->GetLevel()==level,"Inconsistent input levels");
            std::set<int> needed;
            for(auto& row:p.blocks)for(auto& item:row[i])needed.insert(bsgs(item.first).first);
            auto digits=cc->EvalFastRotationPrecompute(input[i]);
            for(int b:needed){
                if(b==0)baby[i][b]=input[i];
                else{baby[i][b]=cc->EvalFastRotation(input[i],b,cc->GetRingDimension()*2,digits);counts.rotate++;}
            }
        }
        Encrypted out(p.blocks.size());size_t finished=0,total=p.diagonals();auto began=Clock::now();
        for(size_t o=0;o<p.blocks.size();o++){
            struct Work{size_t input;int baby;const std::vector<Term>* terms;};
            std::map<int,std::vector<Work>> groups;
            for(size_t i=0;i<input.size();i++)for(auto& item:p.blocks[o][i]){
                auto [b,g]=bsgs(item.first);groups[g].push_back({i,b,&item.second});
            }
            for(auto& group:groups){
                CT sum;
                for(auto& item:group.second){
                    const auto& source=baby[item.input].at(item.baby);
                    auto pt=plain(p.diagonal(*item.terms,group.first),source);
                    auto product=cc->EvalMult(source,pt);counts.ctpt++;
                    if(sum)cc->EvalAddInPlace(sum,product);else sum=std::move(product);
                    finished++;
                    if(finished%200==0)std::cout<<"PROGRESS "<<op.name<<" "<<finished<<"/"<<total<<" seconds="<<seconds(began)<<" rss_kib="<<rss_kib()<<std::endl;
                }
                sum=normalized(std::move(sum));
                if(group.first){sum=cc->EvalRotate(sum,group.first);counts.rotate++;}
                if(out[o])cc->EvalAddInPlace(out[o],sum);else out[o]=std::move(sum);
            }
            check(bool(out[o]),"Empty output block");
            if(op.kind==Kind::Conv){auto pt=plain(channel_values(w.at(op.weight+".bias").data,op.out,o),out[o]);cc->EvalAddInPlace(out[o],pt);}
            check(out[o]->GetLevel()==level+1&&out[o]->GetNoiseScaleDeg()==1,"Unexpected linear depth");
        }
        return out;
    }
    Encrypted polynomial(const Op& op,const Encrypted& input){
        Encrypted out(input.size());
        for(size_t i=0;i<input.size();i++){
            auto pa=plain(channel_values(w.at(op.weight+".a").data,op.out,i),input[i]);
            auto ax=normalized(cc->EvalMult(input[i],pa));counts.ctpt++;
            auto pb=plain(channel_values(w.at(op.weight+".b").data,op.out,i),ax);cc->EvalAddInPlace(ax,pb);
            out[i]=normalized(cc->EvalMult(ax,input[i]));counts.ctct++;
            auto pc=plain(channel_values(w.at(op.weight+".c").data,op.out,i),out[i]);cc->EvalAddInPlace(out[i],pc);
            check(out[i]->GetLevel()==input[i]->GetLevel()+2&&out[i]->GetNoiseScaleDeg()==1,"Unexpected quadratic depth");
        }
        return out;
    }
    Encrypted add(const Op&,const Encrypted& a,const Encrypted& b){
        check(a.size()==b.size(),"Ciphertext skip shape mismatch");Encrypted out(a.size());
        for(size_t i=0;i<a.size();i++){
            out[i]=cc->EvalAdd(a[i],b[i]);
            check(out[i]->GetNoiseScaleDeg()==1,"Skip addition changed scale degree");
            check(out[i]->GetLevel()==std::max(a[i]->GetLevel(),b[i]->GetLevel()),"Skip addition changed level");
        }return out;
    }
};
}
