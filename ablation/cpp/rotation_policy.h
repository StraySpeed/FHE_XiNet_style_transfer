#pragma once
#include "rotation_basis.h"
namespace keytrial {
struct Policy {std::vector<int32_t> keys;std::map<int,std::vector<int>> paths;};
inline Policy load_policy(const std::string& file){
 std::ifstream f(file);check(bool(f),"Cannot read policy");std::string magic;int n;f>>magic>>n;
 check(magic=="FXKEYROUTES1"&&n>=1&&n<=43,"Invalid policy");Policy p;std::set<int>keys;
 for(int i=0;i<n;i++){int k;f>>k;check(k>0&&k<SLOTS&&keys.insert(k).second,"Invalid key");}
 p.keys.assign(keys.begin(),keys.end());int targets;f>>targets;check(targets==43,"Expected 43 targets");
 for(int i=0;i<targets;i++){int t,len;f>>t>>len;check(t>0&&t<SLOTS&&len>=1&&len<SLOTS,"Invalid path header");std::vector<int>path;int sum=0;
  for(int j=0;j<len;j++){int step;f>>step;check(keys.count(step),"Missing key");path.push_back(step);sum=mod(sum+step);}
  check(sum==t&&p.paths.emplace(t,path).second,"Wrong or duplicate route");}
 check(bool(f),"Truncated policy");std::string extra;check(!(f>>extra),"Trailing policy data");return p;
}
class PolicyBackend : public RotationBackend {
 const std::map<int,std::vector<int>> paths;
public:
 explicit PolicyBackend(std::map<int,std::vector<int>> p):RotationBackend(false),paths(std::move(p)){}
 CT rotate(const CT& x,int n){logical_rotations++;auto y=x;
  for(int step:paths.at(mod(n))){y=fxgpu::Backend::rotate(y,step);physical_rotations++;}
  check(y->GetLevel()==x->GetLevel()&&y->GetNoiseScaleDeg()==x->GetNoiseScaleDeg(),"Rotation metadata");return y;
 }
 std::vector<CT> fast_rotations(const CT& x,const std::vector<int32_t>& indices){
  logical_rotations+=indices.size();if(indices.empty())return {};
  if(std::all_of(indices.begin(),indices.end(),[&](int k){return paths.at(k).size()==1;})){
   physical_rotations+=indices.size();explicit_hoists++;return fxgpu::Backend::fast_rotations(x,indices);}
  struct Node{std::map<int,size_t>children;std::vector<size_t>outputs;};std::vector<Node>nodes(1);
  for(size_t i=0;i<indices.size();i++){size_t at=0;
   for(int step:paths.at(indices[i])){auto it=nodes[at].children.find(step);
    if(it==nodes[at].children.end()){size_t child=nodes.size();nodes[at].children.emplace(step,child);nodes.push_back(Node{});at=child;}else at=it->second;}
   nodes[at].outputs.push_back(i);}
  std::vector<CT>result(indices.size());
  std::function<void(size_t,const CT&)>visit=[&](size_t at,const CT& value){
   for(size_t i:nodes[at].outputs)result[i]=value;
   if(nodes[at].children.empty())return;
   auto digits=precompute(value);explicit_hoists++;
   for(auto [step,child]:nodes[at].children){auto ct=fast_rotate(value,step,digits);physical_rotations++;
    check(ct->GetLevel()==x->GetLevel()&&ct->GetNoiseScaleDeg()==x->GetNoiseScaleDeg(),"Batch metadata");visit(child,ct);}
  };visit(0,x);return result;
 }
};
}
