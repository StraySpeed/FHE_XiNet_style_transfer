// CPU-only combinatorial planning; no ciphertexts, keys, or network traffic.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <vector>
struct Pattern {std::vector<int> targets;double fast,hoist;int calls;};
struct Result {double cost=1e100;std::vector<int> keys;uint64_t evaluated=0;};
int main(int argc,char** argv){try{
 if(argc!=4)throw std::runtime_error("Usage: rotation_search INPUT OUTPUT MAX_EXHAUSTIVE_GIANT_KEYS");
 std::ifstream in(argv[1]);int n;in>>n;std::vector<int> large(n);std::array<double,256>w{};
 for(int& k:large)in>>k>>w[k];
 int np;in>>np;std::vector<Pattern> patterns(np);
 for(auto& p:patterns){int m;in>>m>>p.fast>>p.hoist>>p.calls;p.targets.resize(m);for(int& k:p.targets)in>>k;}
 if(!in)throw std::runtime_error("Invalid search input");
 std::ofstream out(argv[2]);out<<std::setprecision(17);
 auto emit=[&](const std::string& group,int k,const Result& r,bool exact){
  out<<"{\"group\":\""<<group<<"\",\"count\":"<<k<<",\"cost\":"<<r.cost<<",\"exhaustive\":"<<(exact?"true":"false")<<",\"evaluated\":"<<r.evaluated<<",\"keys\":[";
  for(size_t i=0;i<r.keys.size();i++){if(i)out<<',';out<<r.keys[i];}out<<"]}\n";out.flush();
  std::cout<<group<<" "<<k<<" cost="<<r.cost<<" evaluated="<<r.evaluated<<std::endl;
 };
 // Exact full-slot routing for 1/2-key endpoints, including mixed spatial and
 // giant generators. Costs are estimates; very long chains are not executed.
 std::vector<int> all;for(int k=1;k<=7;k++){all.push_back(k);all.push_back(32768-k);}for(int k:large)all.push_back(k*128);
 std::sort(all.begin(),all.end());
 auto full_score=[&](const std::vector<int>& keys){
  int gcd=32768;for(int k:keys)gcd=std::gcd(gcd,k);if(gcd!=1)return 1e100;
  std::vector<int>dist(32768,-1),prev(32768,-1),q(32768);std::vector<bool>wanted(32768);for(int t:all)wanted[t]=true;
  int head=0,tail=1,left=all.size();q[0]=0;dist[0]=0;
  while(head<tail&&left){int x=q[head++];for(int k:keys){int y=(x+k)&32767;if(dist[y]>=0)continue;dist[y]=dist[x]+1;prev[y]=x;q[tail++]=y;if(wanted[y])left--;}}
  double value=0;for(int k:large)value+=w[k]*dist[k*128];
  std::vector<unsigned char>edges(32768),parents(32768);
  for(auto& p:patterns){std::fill(edges.begin(),edges.end(),0);std::fill(parents.begin(),parents.end(),0);int ec=0,pc=0;
   for(int t:p.targets){int x=(t+32768)&32767;while(x){if(edges[x])break;edges[x]=1;ec++;int y=prev[x];if(!parents[y]){parents[y]=1;pc++;}x=y;}}
   value+=ec*p.fast+pc*p.hoist;
  }return value;
 };
 std::vector<Result> full(44);
 for(int count:{1,2}){auto& best=full[count];
  for(size_t i=0;i<all.size();i++)for(size_t j=(count==1?i:i+1);j<(count==1?i+1:all.size());j++){
   std::vector<int>keys{all[i]};if(count==2)keys.push_back(all[j]);best.evaluated++;
   double value=full_score(keys);if(value<best.cost){best.cost=value;best.keys=keys;}}
  emit("full",count,best,true);
 }
 std::array<Result,15> sbest;
 std::vector<int> spatial;for(int i=1;i<=7;i++){spatial.push_back(-i);spatial.push_back(i);}
 for(unsigned mask=1;mask<(1u<<14);mask++){
  int cnt=__builtin_popcount(mask);std::vector<int> keys;bool pos=false,neg=false;
  for(int i=0;i<14;i++)if(mask&(1u<<i)){keys.push_back(spatial[i]);pos|=spatial[i]>0;neg|=spatial[i]<0;}
  if(!pos||!neg)continue;
  std::array<int,29> prev,dist;prev.fill(-1);dist.fill(-1);std::array<int,29>q;int head=0,tail=0;q[tail++]=14;dist[14]=0;
  while(head<tail){int x=q[head++];for(int k:keys){int y=x+k;if(y<0||y>=29||dist[y]>=0)continue;dist[y]=dist[x]+1;prev[y]=x;q[tail++]=y;}}
  double cost=0;bool reachable=true;
  for(auto& p:patterns){unsigned edges=0,parents=0;
   for(int t:p.targets){int x=t+14;if(dist[x]<0){reachable=false;break;}
    while(x!=14){edges|=1u<<x;parents|=1u<<prev[x];x=prev[x];}}
   if(!reachable)break;
   cost+=__builtin_popcount(edges)*p.fast+__builtin_popcount(parents)*p.hoist;
  }
  if(reachable){auto& r=sbest[cnt];r.evaluated++;if(cost<r.cost){r.cost=cost;r.keys=keys;}}
 }
 for(int k=2;k<=14;k++)if(sbest[k].cost<1e90)emit("spatial",k,sbest[k],true);
 double total=0;for(double x:w)total+=x;
 auto large_score=[&](const std::vector<int>& keys,double cutoff){
  int gcd=256;for(int k:keys)gcd=std::gcd(gcd,k);if(gcd!=1)return 1e100;
  std::array<int,256>dist,q;dist.fill(-1);dist[0]=0;int head=0,tail=1;q[0]=0;double value=0,left=total;int found=0;
  while(head<tail){int x=q[head++],next=dist[x]+1;
   if(value+left*next>cutoff+1e-9)return 1e100;
   for(int k:keys){int y=(x+k)&255;if(dist[y]>=0)continue;dist[y]=next;q[tail++]=y;
    if(w[y]>0){value+=next*w[y];left-=w[y];if(++found==n)return value;}}
  }return 1e100;
 };
 int maxk=std::stoi(argv[3]);if(maxk<1||maxk>8)throw std::runtime_error("Exhaustive max must be 1..8");
 std::vector<Result> lbest(30);std::vector<int> chosen;
 for(int k=1;k<=maxk;k++){
  auto& result=lbest[k];
  std::function<void(int)> visit=[&](int begin){
   if(int(chosen.size())==k){result.evaluated++;double c=large_score(chosen,result.cost);if(c<result.cost-1e-9){result.cost=c;result.keys=chosen;}return;}
   for(int i=begin;i<=n-(k-int(chosen.size()));i++){chosen.push_back(large[i]);visit(i+1);chosen.pop_back();}
  };visit(0);emit("giant",k,result,true);
 }
 // Supply feasible points for the rest of the curve. Separate lower bounds
 // determine whether an unexplored higher budget can affect the optimum.
 for(int k=maxk+1;k<=n;k++){
  auto& result=lbest[k];auto base=lbest[k-1].keys;
  for(int add:large)if(std::find(base.begin(),base.end(),add)==base.end()){
   auto keys=base;keys.push_back(add);std::sort(keys.begin(),keys.end());result.evaluated++;
   double c=large_score(keys,result.cost);if(c<result.cost-1e-9){result.cost=c;result.keys=keys;}}
  bool changed=true;
  while(changed){changed=false;auto current=result.keys;
   for(size_t i=0;i<current.size();i++)for(int add:large)if(std::find(current.begin(),current.end(),add)==current.end()){
    auto keys=current;keys[i]=add;std::sort(keys.begin(),keys.end());result.evaluated++;
    double c=large_score(keys,result.cost);if(c<result.cost-1e-9){result.cost=c;result.keys=keys;changed=true;}}
  }emit("giant",k,result,false);
 }
 // Cross-check the group restriction using full-slot shortest routes, forward
 // additions, and 1-for-1 exchanges near the relevant low-budget region.
 for(int k=3;k<=43;k++){
  auto& result=full[k];
  auto evaluate=[&](std::vector<int> keys){std::sort(keys.begin(),keys.end());result.evaluated++;
   double c=full_score(keys);if(c<result.cost-1e-9){result.cost=c;result.keys=keys;return true;}return false;};
  double best_split=1e100;std::vector<int>seed;
  for(int s=2;s<=14;s++){int g=k-s;if(g<1||g>29)continue;
   double c=sbest[s].cost+lbest[g].cost;if(c<best_split){best_split=c;seed=sbest[s].keys;for(int& x:seed)x=(x+32768)&32767;for(int x:lbest[g].keys)seed.push_back(x*128);}}
  if(!seed.empty())evaluate(seed);
  for(int add:all)if(std::find(full[k-1].keys.begin(),full[k-1].keys.end(),add)==full[k-1].keys.end()){
   auto keys=full[k-1].keys;keys.push_back(add);evaluate(keys);}
  if(k<=14){bool changed=true;while(changed){changed=false;auto current=result.keys;
   for(size_t i=0;i<current.size();i++)for(int add:all)if(std::find(current.begin(),current.end(),add)==current.end()){
    auto keys=current;keys[i]=add;changed|=evaluate(keys);}}}
  emit("mixed",k,result,false);
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
