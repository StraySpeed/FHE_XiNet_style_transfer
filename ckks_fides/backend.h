#pragma once
#include "cpu_primitives.h"
#include <any>
#include <memory>
#ifdef FX_FIDES
#include <fideslib.hpp>
#include <cuda_runtime_api.h>
#endif

namespace fxgpu {
using namespace fx;
#ifdef FX_FIDES
using CT = fideslib::Ciphertext<fideslib::DCRTPoly>;
using PT = fideslib::Plaintext;
using Digits = std::shared_ptr<void>;
class Backend {
public:
    fideslib::CryptoContext<fideslib::DCRTPoly> cc;
    fideslib::KeyPair<fideslib::DCRTPoly> keys;
    static constexpr bool gpu = true;
    static constexpr const char* name = "FIDESlib_GPU";
    size_t device_initial_used=0, device_peak_used=0, device_total=0;
    Backend() {
        cuda_ok(cudaSetDevice(0)); sample_memory(); device_initial_used=device_peak_used;
        fideslib::CCParams<fideslib::CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth(30); p.SetScalingModSize(40); p.SetFirstModSize(60);
        p.SetBatchSize(SLOTS); p.SetSecurityLevel(fideslib::HEStd_128_classic);
        p.SetSecretKeyDist(fideslib::UNIFORM_TERNARY);
        p.SetKeySwitchTechnique(fideslib::HYBRID); p.SetNumLargeDigits(3);
        p.SetScalingTechnique(fideslib::FLEXIBLEAUTO);
        p.SetDevices({0}); p.SetPlaintextAutoload(false); p.SetCiphertextAutoload(false);
        cc=fideslib::GenCryptoContext(p);
        cc->Enable(fideslib::PKE); cc->Enable(fideslib::KEYSWITCH);
        cc->Enable(fideslib::LEVELEDSHE); cc->Enable(fideslib::ADVANCEDSHE);
        check(cc->GetRingDimension()==65536,"Unexpected GPU ring dimension");
    }
    static void cuda_ok(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
    void sync(){cuda_ok(cudaDeviceSynchronize());}
    fx::CC cpu_context(){return std::any_cast<fx::CC>(cc->cpu);}
    void sample_memory(){size_t available;cuda_ok(cudaMemGetInfo(&available,&device_total));device_peak_used=std::max(device_peak_used,device_total-available);}
    void setup(const std::vector<int32_t>& rotations){
        keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);
        cc->EvalRotateKeyGen(keys.secretKey,rotations);cc->LoadContext(keys.publicKey);sync();sample_memory();
    }
    PT encode(const Vec& v,unsigned level){return cc->MakeCKKSPackedPlaintext(v,1,level);}
    void upload(PT& p){cc->LoadPlaintext(p);}
    void upload(CT& c){cc->LoadCiphertext(c);}
    void download(CT& c){cc->UnloadCiphertext(c);}
    CT encrypt(const Vec& v,unsigned level=0){auto p=encode(v,level);return cc->Encrypt(keys.publicKey,p);}
    Vec decrypt(CT& c){PT p;cc->Decrypt(keys.secretKey,c,&p);p->SetLength(SLOTS);return p->GetRealPackedValue();}
    Digits precompute(const CT& x){return cc->EvalFastRotationPrecompute(x);}
    CT fast_rotate(const CT& x,int n,const Digits& d){return cc->EvalFastRotation(x,n,131072,d);}
    std::vector<CT> fast_rotations(const CT& x,const std::vector<int32_t>& indices){
        if(indices.empty())return {};
        // Only FIDESlib's vector overload actually reuses the decomposition.
        return cc->EvalFastRotation(x,indices,131072,cc->EvalFastRotationPrecompute(x));
    }
    CT rotate(const CT& x,int n){return cc->EvalRotate(x,n);}
    CT mult(const CT& x,PT& p){return cc->EvalMult(x,p);}
    CT mult(const CT& x,const CT& y){return cc->EvalMult(x,y);}
    CT add(const CT& x,const CT& y){return cc->EvalAdd(x,y);}
    void add_inplace(CT& x,const CT& y){cc->EvalAddInPlace(x,y);}
    void add_plain(CT& x,PT& p){cc->EvalAddInPlace(x,p);}
    void madd(CT& accumulator,const CT& x,PT& p){auto y=mult(x,p);if(accumulator)add_inplace(accumulator,y);else accumulator=std::move(y);}
    void rescale(CT& x){check(x->GetNoiseScaleDeg()==2,"GPU rescale input degree");cc->RescaleInPlace(x);check(x->GetNoiseScaleDeg()==1,"GPU rescale output degree");}
};
#else
using CT = fx::CT;
using PT = lbcrypto::Plaintext;
using Digits = std::shared_ptr<std::vector<lbcrypto::DCRTPoly>>;
class Backend {
    std::unique_ptr<fxtrial::Encoder> encoder;
public:
    fx::CC cc;
    lbcrypto::KeyPair<lbcrypto::DCRTPoly> keys;
    static constexpr bool gpu = false;
    static constexpr const char* name = "OpenFHE_CPU";
    size_t device_initial_used=0,device_peak_used=0,device_total=0;
    Backend():encoder(nullptr),cc(fx::context()){encoder=std::make_unique<fxtrial::Encoder>(cc,true);}
    void sync(){}
    fx::CC cpu_context(){return cc;}
    void sample_memory(){}
    void setup(const std::vector<int32_t>& rotations){keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);cc->EvalRotateKeyGen(keys.secretKey,rotations);}
    PT encode(const Vec& v,unsigned level){return encoder->encode(v,level);}
    void upload(PT&){}
    void upload(CT&){}
    void download(CT&){}
    CT encrypt(const Vec& v,unsigned level=0){return cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(v,1,level));}
    Vec decrypt(CT& c){PT p;cc->Decrypt(keys.secretKey,c,&p);p->SetLength(SLOTS);return p->GetRealPackedValue();}
    Digits precompute(const CT& x){return cc->EvalFastRotationPrecompute(x);}
    CT fast_rotate(const CT& x,int n,const Digits& d){return cc->EvalFastRotation(x,n,131072,d);}
    std::vector<CT> fast_rotations(const CT& x,const std::vector<int32_t>& indices){
        if(indices.empty())return {};
        auto d=precompute(x);std::vector<CT> result;
        for(auto n:indices)result.push_back(fast_rotate(x,n,d));
        return result;
    }
    CT rotate(const CT& x,int n){return cc->EvalRotate(x,n);}
    CT mult(const CT& x,PT& p){return cc->EvalMult(x,p);}
    CT mult(const CT& x,const CT& y){return cc->EvalMult(x,y);}
    CT add(const CT& x,const CT& y){return cc->EvalAdd(x,y);}
    void add_inplace(CT& x,const CT& y){cc->EvalAddInPlace(x,y);}
    void add_plain(CT& x,PT& p){cc->EvalAddInPlace(x,p);}
    void madd(CT& a,const CT& x,PT& p){fxtrial::multiply_add(cc,a,x,p);}
    void rescale(CT& x){check(x->GetNoiseScaleDeg()==2,"CPU rescale input degree");cc->GetScheme()->ModReduceInternalInPlace(x,1);check(x->GetNoiseScaleDeg()==1,"CPU rescale output degree");}
};
#endif
using Encrypted = std::vector<CT>;

// Only model-dependent public preparation is excluded. All transfers, allocation,
// release, synchronization and ciphertext operations stay in the online interval.
struct Meter {
    Backend& backend;
    double preparation=0,upload=0,download=0;
    std::map<std::string,double> operations;
    explicit Meter(Backend& b):backend(b){}
    template<class F> void prepare(F f){backend.sync();auto t=Clock::now();f();preparation+=seconds(t);}
    template<class F> void phase(const std::string& name,F f){backend.sync();auto t=Clock::now();f();backend.sync();operations[name]+=seconds(t);backend.sample_memory();}
    void load(std::vector<PT>& tile){phase("weight_upload",[&]{for(auto& p:tile)backend.upload(p);});}
};
}
