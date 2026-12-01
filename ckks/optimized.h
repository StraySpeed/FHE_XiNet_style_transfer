#pragma once
#include "encrypted.h"
#include "math/dftransform.h"

namespace fxopt {
using namespace fx;
using namespace lbcrypto;

// Same CKKS quantization as OpenFHE's native-64 full-slot, scale-degree-1
// encoder, restricted to bounded public weights. No quantization change.
// OpenFHE performs the FFT and NTT; RNS lifting is parallel over limbs.
class Encoder {
    CC cc;
    std::shared_ptr<CryptoParametersCKKSRNS> cp;
    std::map<unsigned,std::shared_ptr<DCRTPoly::Params>> levels;
public:
    explicit Encoder(CC c):cc(std::move(c)),cp(std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters())){}
    Plaintext encode(const Vec& input,unsigned level) {
        check(input.size()==SLOTS,"Fast encoder requires all real slots");
        auto it=levels.find(level);
        if(it==levels.end()){
            auto params=std::make_shared<DCRTPoly::Params>(*cp->GetElementParams());
            for(unsigned j=0;j<level;j++)params->PopLastParam();
            it=levels.emplace(level,std::move(params)).first;
        }
        const auto& params=it->second;
        const double scale=cp->GetScalingFactorReal(level);
        std::vector<std::complex<double>> z(input.begin(),input.end());
        DiscreteFourierTransform::FFTSpecialInv(z,2*cc->GetRingDimension());
        std::vector<int64_t> coeff(2*SLOTS);
        for(int j=0;j<SLOTS;j++){
            z[j]*=scale;
            // No OpenFHE overflow approximation branch is allowed here.
            check(std::isfinite(z[j].real())&&std::isfinite(z[j].imag())&&
                  std::abs(z[j].real())<std::ldexp(1.,60)&&std::abs(z[j].imag())<std::ldexp(1.,60),"Public coefficient outside exact encoder range");
            coeff[j]=std::llround(z[j].real());coeff[j+SLOTS]=std::llround(z[j].imag());
        }
        DCRTPoly value(params,Format::EVALUATION,false);
        auto& limbs=value.GetAllElements();int count=limbs.size();
        #pragma omp parallel for schedule(static) num_threads(2)
        for(int k=0;k<count;k++){
            auto np=params->GetParams()[k];uint64_t q=np->GetModulus().ConvertToInt();
            NativeVector values(2*SLOTS,np->GetModulus());
            for(int j=0;j<2*SLOTS;j++){
                auto v=coeff[j];uint64_t r=uint64_t(v<0?-v:v)%q;
                values[j]=NativeInteger(v<0&&r?q-r:r);
            }
            NativePoly poly(np,Format::COEFFICIENT,false);
            poly.SetValues(std::move(values),Format::COEFFICIENT);
            poly.SetFormat(Format::EVALUATION);
            limbs[k]=std::move(poly);
        }
        auto pt=std::make_shared<CKKSPackedEncoding>(params,cp->GetEncodingParams());
        pt->GetElement<DCRTPoly>()=std::move(value);
        pt->SetSlots(SLOTS);pt->SetLevel(level);pt->SetNoiseScaleDeg(1);pt->SetScalingFactor(scale);
        return pt;
    }
};

// All terms in one BSGS group already have identical public level and scale.
// Avoid product ciphertext allocation, plaintext morphing and add-time copies.
// The first product uses OpenFHE to obtain exactly its metadata conventions.
inline void multiply_add(CC cc,CT& sum,const CT& x,const Plaintext& p){
    check(x->GetNoiseScaleDeg()==1&&p->GetNoiseScaleDeg()==1&&x->GetLevel()==p->GetLevel(),"Fused product requires aligned degree-one operands");
    if(!sum){sum=cc->EvalMult(x,p);return;}
    check(sum->GetLevel()==x->GetLevel()&&sum->GetNoiseScaleDeg()==2&&sum->GetScalingFactor()==x->GetScalingFactor()*p->GetScalingFactor(),"Fused sum metadata mismatch");
    const auto& a=x->GetElements();auto& y=sum->GetElements();const auto& b=p->GetElement<DCRTPoly>().GetAllElements();
    check(a.size()==2&&y.size()==2&&b.size()==a[0].GetNumOfElements(),"Fused product shape mismatch");
    const int towers=b.size();
    #pragma omp parallel for schedule(static) num_threads(2)
    for(int t=0;t<towers;t++){
        const auto& a0=a[0].GetAllElements()[t];const auto& a1=a[1].GetAllElements()[t];
        auto& y0=y[0].GetAllElements()[t];auto& y1=y[1].GetAllElements()[t];
        const auto& pt=b[t];const auto q=pt.GetModulus(),mu=q.ComputeMu();
        for(int j=0;j<2*SLOTS;j++){
            y0[j].ModAddFastEq(a0[j].ModMulFast(pt[j],q,mu),q);
            y1[j].ModAddFastEq(a1[j].ModMulFast(pt[j],q,mu),q);
        }
    }
}

struct Profile{double diagonal=0,encode=0,multiply_add=0,rotations=0,rescale=0,bias=0;};
class Server {
    CC cc;const Weights& w;const Programs& plans;Encoder encoder;fx::Server unchanged;
    bool fast_encode;
public:
    Counts counts;Profile profile;
    Server(CC c,const Weights& weights,const Programs& programs,bool fast=true)
      :cc(c),w(weights),plans(programs),encoder(c),unchanged(c,weights,programs),fast_encode(fast){}
    Encrypted linear(const Op& op,const Encrypted& input){
        const auto& p=plans.at(op.name);unsigned level=input[0]->GetLevel();
        auto time=Clock::now();std::vector<std::map<int,CT>> baby(input.size());
        for(size_t i=0;i<input.size();i++){
            check(input[i]->GetNoiseScaleDeg()==1&&input[i]->GetLevel()==level,"Linear input metadata mismatch");
            std::set<int> needed;
            for(auto& row:p.blocks)for(auto& item:row[i])needed.insert(bsgs(item.first).first);
            auto digits=cc->EvalFastRotationPrecompute(input[i]);
            for(int b:needed){if(b==0)baby[i][b]=input[i];else{baby[i][b]=cc->EvalFastRotation(input[i],b,2*cc->GetRingDimension(),digits);counts.rotate++;}}
        }
        profile.rotations+=seconds(time);Encrypted out(p.blocks.size());size_t done=0;auto began=Clock::now();
        for(size_t o=0;o<p.blocks.size();o++){
            struct Work{size_t source;int baby;const std::vector<Term>* terms;};
            std::map<int,std::vector<Work>> groups;
            for(size_t i=0;i<input.size();i++)for(auto& item:p.blocks[o][i]){auto [b,g]=bsgs(item.first);groups[g].push_back({i,b,&item.second});}
            for(auto& group:groups){
                CT sum;
                for(auto& item:group.second){
                    const auto& x=baby[item.source].at(item.baby);
                    time=Clock::now();auto d=p.diagonal(*item.terms,group.first);profile.diagonal+=seconds(time);
                    time=Clock::now();auto pt=fast_encode?encoder.encode(d,level):cc->MakeCKKSPackedPlaintext(d,1,level);profile.encode+=seconds(time);counts.encode++;
                    time=Clock::now();multiply_add(cc,sum,x,pt);profile.multiply_add+=seconds(time);counts.ctpt++;
                    if(++done%400==0)std::cout<<"PROGRESS "<<op.name<<" "<<done<<"/"<<p.diagonals()<<" seconds="<<seconds(began)<<std::endl;
                }
                time=Clock::now();cc->GetScheme()->ModReduceInternalInPlace(sum,1);counts.rescale++;profile.rescale+=seconds(time);
                time=Clock::now();if(group.first){sum=cc->EvalRotate(sum,group.first);counts.rotate++;}
                if(out[o])cc->EvalAddInPlace(out[o],sum);else out[o]=std::move(sum);profile.rotations+=seconds(time);
            }
            time=Clock::now();if(op.kind==Kind::Conv){auto pt=cc->MakeCKKSPackedPlaintext(channel_values(w.at(op.weight+".bias").data,op.out,o),1,level+1);cc->EvalAddInPlace(out[o],pt);counts.encode++;}profile.bias+=seconds(time);
            check(out[o]->GetLevel()==level+1&&out[o]->GetNoiseScaleDeg()==1,"Linear depth changed");
        }
        return out;
    }
    Encrypted polynomial(const Op& o,const Encrypted& x){return unchanged.polynomial(o,x);}
    Encrypted add(const Op& o,const Encrypted& a,const Encrypted& b){return unchanged.add(o,a,b);}
    Counts total()const{auto n=counts;auto m=unchanged.counts;n.rotate+=m.rotate;n.ctpt+=m.ctpt;n.ctct+=m.ctct;n.encode+=m.encode;n.rescale+=m.rescale;return n;}
};
}
