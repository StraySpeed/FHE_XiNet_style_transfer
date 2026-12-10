#pragma once
#include "../../ckks_fides/backend.h"
#include <functional>

namespace keytrial {
using namespace fx;
inline std::vector<int32_t> basis13(){
    std::vector<int32_t> keys;
    for(int v:{1,-1,2,-2,4,-4,128,-128,256,-256,512,-512,16384})keys.push_back(mod(v));
    std::sort(keys.begin(),keys.end());return keys;
}
// Current BSGS rotations are +/-1..7, or +/-128*(1..7),
// with an optional half-vector rotation. No arbitrary unsupported fallback.
inline std::vector<int> path13(int rotation){
    rotation=mod(rotation);if(!rotation)return {};
    std::vector<int> best;
    for(int half:{0,SLOTS/2}){
        int x=mod(rotation-half+SLOTS/2)-SLOTS/2,unit=0;
        if(std::abs(x)<=7)unit=1;
        else if(x%128==0&&std::abs(x)/128<=7)unit=128;
        if(!unit)continue;
        std::vector<int> path;int value=std::abs(x)/unit,sign=x<0?-1:1;
        for(int bit=0;bit<3;bit++)if(value&(1<<bit))path.push_back(mod(sign*unit*(1<<bit)));
        if(half)path.push_back(half);
        if(best.empty()||path.size()<best.size())best=path;
    }
    check(!best.empty(),"Rotation cannot be represented by the 13-key basis: "+std::to_string(rotation));
    int sum=0;for(int k:best)sum=mod(sum+k);check(sum==rotation,"Invalid composed path");return best;
}

class RotationBackend : public fxgpu::Backend {
    bool composed;
public:
    uint64_t physical_rotations=0,explicit_hoists=0,logical_rotations=0;
    explicit RotationBackend(bool use13):composed(use13){}
    void reset_counts(){physical_rotations=explicit_hoists=logical_rotations=0;}
    CT rotate(const CT& x,int n){
        logical_rotations++;
        if(!composed){physical_rotations++;return fxgpu::Backend::rotate(x,n);}
        auto result=x;
        for(int step:path13(n)){
            result=fxgpu::Backend::rotate(result,step);physical_rotations++;
        }
        check(result->GetLevel()==x->GetLevel()&&result->GetNoiseScaleDeg()==x->GetNoiseScaleDeg(),"Rotation changed level/scale degree");
        return result;
    }
    std::vector<CT> fast_rotations(const CT& x,const std::vector<int32_t>& indices){
        logical_rotations+=indices.size();
        if(indices.empty())return {};
        if(!composed){physical_rotations+=indices.size();explicit_hoists++;return fxgpu::Backend::fast_rotations(x,indices);}
        // Share prefixes of deterministic ascending-bit paths. Each prefix
        // hoists once for all its children; no ciphertext cache crosses calls.
        struct Node{int offset=0;std::map<int,size_t> children;std::vector<size_t> outputs;};
        std::vector<Node> nodes(1);
        for(size_t i=0;i<indices.size();i++){
            size_t at=0;
            for(int step:path13(indices[i])){
                auto it=nodes[at].children.find(step);
                if(it==nodes[at].children.end()){
                    size_t child=nodes.size();int offset=mod(nodes[at].offset+step);
                    nodes[at].children.emplace(step,child);nodes.push_back(Node{offset,{},{}});at=child;
                }else at=it->second;
            }
            nodes[at].outputs.push_back(i);
        }
        std::vector<CT> result(indices.size());
        std::function<void(size_t,const CT&)> visit=[&](size_t at,const CT& value){
            for(size_t i:nodes[at].outputs)result[i]=value;
            if(nodes[at].children.empty())return;
            auto digits=precompute(value);explicit_hoists++;
            for(auto [step,child]:nodes[at].children){
                auto ct=fast_rotate(value,step,digits);physical_rotations++;
                check(ct->GetLevel()==x->GetLevel()&&ct->GetNoiseScaleDeg()==x->GetNoiseScaleDeg(),"Composed rotation changed level/scale");
                visit(child,ct);
            }
        };
        visit(0,x);return result;
    }
};
}
