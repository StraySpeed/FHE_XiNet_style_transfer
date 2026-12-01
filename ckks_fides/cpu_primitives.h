#pragma once
#include "../ckks/encrypted.h"
#include "math/dftransform.h"

namespace fxtrial {
using namespace fx;
using namespace lbcrypto;
inline std::pair<int,int> partition(int k,int width){int b=k%width;if(b>=width/2)b-=width;return {mod(b),mod(k-b)};}

// Same CKKS quantization as OpenFHE's native-64 full-slot, scale-degree-1
// encoder, restricted to bounded public weights. No quantization change.
// OpenFHE performs the FFT and NTT; RNS lifting is parallel over limbs.
class Encoder {
    CC cc;
    bool residue_fast;
    std::shared_ptr<CryptoParametersCKKSRNS> cp;
    std::map<unsigned,std::shared_ptr<DCRTPoly::Params>> levels;
public:
    uint64_t fast_limbs=0,fallback_limbs=0;
    explicit Encoder(CC c,bool fast=false):cc(std::move(c)),residue_fast(fast),cp(std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters())){}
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
        std::vector<int64_t> coeff(2*SLOTS);uint64_t max_abs=0;
        for(int j=0;j<SLOTS;j++){
            z[j]*=scale;
            // No OpenFHE overflow approximation branch is allowed here.
            check(std::isfinite(z[j].real())&&std::isfinite(z[j].imag())&&
                  std::abs(z[j].real())<std::ldexp(1.,60)&&std::abs(z[j].imag())<std::ldexp(1.,60),"Public coefficient outside exact encoder range");
            coeff[j]=std::llround(z[j].real());coeff[j+SLOTS]=std::llround(z[j].imag());
            if(residue_fast){max_abs=std::max(max_abs,uint64_t(std::abs(coeff[j])));max_abs=std::max(max_abs,uint64_t(std::abs(coeff[j+SLOTS])));}
        }
        DCRTPoly value(params,Format::EVALUATION,false);
        auto& limbs=value.GetAllElements();int count=limbs.size();
        #pragma omp parallel for schedule(static) num_threads(2)
        for(int k=0;k<count;k++){
            auto np=params->GetParams()[k];uint64_t q=np->GetModulus().ConvertToInt();
            NativeVector values(2*SLOTS,np->GetModulus());
            if(residue_fast&&max_abs<q){
                for(int j=0;j<2*SLOTS;j++){auto v=coeff[j];values[j]=NativeInteger(v<0?q-uint64_t(-v):uint64_t(v));}
            }else{
                for(int j=0;j<2*SLOTS;j++){auto v=coeff[j];uint64_t r=uint64_t(v<0?-v:v)%q;values[j]=NativeInteger(v<0&&r?q-r:r);}
            }
            NativePoly poly(np,Format::COEFFICIENT,false);
            poly.SetValues(std::move(values),Format::COEFFICIENT);
            poly.SetFormat(Format::EVALUATION);
            limbs[k]=std::move(poly);
        }
        for(auto& np:params->GetParams()){if(residue_fast&&max_abs<np->GetModulus().ConvertToInt())fast_limbs++;else fallback_limbs++;}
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

} // namespace fxtrial
