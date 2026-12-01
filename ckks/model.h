#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace fx {
using Vec=std::vector<double>;
struct Tensor {std::vector<uint32_t> shape;Vec data;};
using Weights=std::map<std::string,Tensor>;
inline void check(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
template<class T>T read(std::istream& in){T x{};in.read(reinterpret_cast<char*>(&x),sizeof(x));check(bool(in),"Truncated binary");return x;}
inline Weights load(const std::string& path){
    std::ifstream in(path,std::ios::binary);check(bool(in),"Cannot open "+path);
    char magic[8];in.read(magic,8);check(std::string(magic,8)==std::string("FXCKKS1\0",8),"Wrong binary format");
    auto count=read<uint32_t>(in);check(count<100,"Too many tensors");Weights result;
    for(uint32_t t=0;t<count;t++){
        auto n=read<uint32_t>(in);check(n<200,"Invalid name");std::string name(n,' ');in.read(name.data(),n);
        auto dims=read<uint32_t>(in);check(dims>0&&dims<=4,"Invalid rank");Tensor a;uint64_t expected=1;
        for(uint32_t j=0;j<dims;j++){auto d=read<uint32_t>(in);check(d>0&&d<=1024,"Invalid shape");a.shape.push_back(d);expected*=d;}
        auto size=read<uint64_t>(in);check(size==expected&&size<1000000,"Invalid tensor size");a.data.resize(size);
        in.read(reinterpret_cast<char*>(a.data.data()),size*sizeof(double));check(bool(in),"Truncated tensor");
        check(std::all_of(a.data.begin(),a.data.end(),[](double x){return std::isfinite(x);}),"Nonfinite tensor");
        check(result.emplace(name,std::move(a)).second,"Duplicate tensor");
    }
    return result;
}
struct Shape{int c,h;int count()const{return c*h*h;}};
enum class Kind{Conv,Pool,Up,Poly,Add};
struct Op{std::string name,weight;Kind kind;int a,b;Shape in,out;int kernel=0;};
inline std::vector<Op> graph(){
    std::vector<Op> ops;
    auto add=[&](std::string n,Kind k,int a,Shape in,Shape out,std::string w="",int kernel=0,int b=-1){
        ops.push_back({n,w,k,a,b,in,out,kernel});return int(ops.size());};
    int stem=add("stem",Kind::Conv,0,{3,128},{16,128},"stem",3);
    int p1=add("pool1",Kind::Pool,stem,{16,128},{16,64});
    int en64=add("enc64",Kind::Conv,p1,{16,64},{32,64},"enc64",3);
    int e64=add("act64",Kind::Poly,en64,{32,64},{32,64},"act64");
    int p2=add("pool2",Kind::Pool,e64,{32,64},{32,32});
    int en32=add("enc32",Kind::Conv,p2,{32,32},{64,32},"enc32",3);
    int z=add("act32",Kind::Poly,en32,{64,32},{64,32},"act32");
    for(int b=0;b<3;b++){
        std::string pre="body."+std::to_string(b);int before=z;
        z=add(pre+".conv1",Kind::Conv,z,{64,32},{64,32},pre+".conv1",3);
        z=add(pre+".act",Kind::Poly,z,{64,32},{64,32},pre+".act");
        z=add(pre+".conv2",Kind::Conv,z,{64,32},{64,32},pre+".conv2",3);
        z=add(pre+".add",Kind::Add,z,{64,32},{64,32},"",0,before);
    }
    z=add("reduce32",Kind::Conv,z,{64,32},{32,32},"reduce32",1);
    z=add("up64",Kind::Up,z,{32,32},{32,64});
    z=add("dec64",Kind::Conv,z,{32,64},{32,64},"dec64",3);
    z=add("skip64",Kind::Add,z,{32,64},{32,64},"",0,e64);
    z=add("dec_act",Kind::Poly,z,{32,64},{32,64},"dec_act");
    z=add("reduce64",Kind::Conv,z,{32,64},{16,64},"reduce64",1);
    z=add("up128",Kind::Up,z,{16,64},{16,128});
    z=add("skip128",Kind::Add,z,{16,128},{16,128},"",0,stem);
    add("head",Kind::Conv,z,{16,128},{3,128},"head",3);
    return ops;
}
inline Vec direct(const Op& op,const Weights& w,const Vec& x,const Vec& other={}){
    Vec y(op.out.count());int hi=op.in.h,ho=op.out.h,ci=op.in.c,co=op.out.c;
    if(op.kind==Kind::Conv){
        const auto& wt=w.at(op.weight+".weight");const auto& b=w.at(op.weight+".bias").data;
        check(wt.shape==std::vector<uint32_t>({uint32_t(co),uint32_t(ci),uint32_t(op.kernel),uint32_t(op.kernel)}),"Weight shape mismatch");
        const auto& a=wt.data;int k=op.kernel,p=k/2;
        #pragma omp parallel for schedule(static)
        for(int o=0;o<co;o++){
            std::fill(y.begin()+o*ho*ho,y.begin()+(o+1)*ho*ho,b[o]);
            for(int i=0;i<ci;i++)for(int ky=0;ky<k;ky++)for(int kx=0;kx<k;kx++){
                double v=a[((o*ci+i)*k+ky)*k+kx];int dy=ky-p,dx=kx-p;
                for(int r=std::max(0,-dy);r<std::min(ho,hi-dy);r++)
                    for(int c=std::max(0,-dx);c<std::min(ho,hi-dx);c++)
                        y[(o*ho+r)*ho+c]+=v*x[(i*hi+r+dy)*hi+c+dx];
            }
        }
    }else if(op.kind==Kind::Pool){
        for(int i=0;i<co;i++)for(int r=0;r<ho;r++)for(int c=0;c<ho;c++)
            y[(i*ho+r)*ho+c]=.25*(x[(i*hi+2*r)*hi+2*c]+x[(i*hi+2*r)*hi+2*c+1]+x[(i*hi+2*r+1)*hi+2*c]+x[(i*hi+2*r+1)*hi+2*c+1]);
    }else if(op.kind==Kind::Up){
        for(int i=0;i<co;i++)for(int r=0;r<ho;r++)for(int c=0;c<ho;c++)y[(i*ho+r)*ho+c]=x[(i*hi+r/2)*hi+c/2];
    }else if(op.kind==Kind::Poly){
        const auto& a=w.at(op.weight+".a").data;const auto& b=w.at(op.weight+".b").data;const auto& cc=w.at(op.weight+".c").data;
        for(int i=0;i<co;i++)for(int j=0;j<ho*ho;j++){int p=i*ho*ho+j;y[p]=(a[i]*x[p]+b[i])*x[p]+cc[i];}
    }else{check(other.size()==x.size(),"Add shape mismatch");for(size_t j=0;j<y.size();j++)y[j]=x[j]+other[j];}
    return y;
}
inline double maxerr(const Vec& x,const Vec& y){check(x.size()==y.size(),"Error shape mismatch");double v=0;for(size_t i=0;i<x.size();i++)v=std::max(v,std::abs(x[i]-y[i]));return v;}
inline std::vector<int> uses(const std::vector<Op>& ops){std::vector<int> u(ops.size()+1);for(auto& o:ops){u[o.a]++;if(o.b>=0)u[o.b]++;}return u;}
template<class Value,class Linear,class Poly,class Add,class Callback>
Value network(const std::vector<Op>& ops,Value input,Linear linear,Poly poly,Add add,Callback callback){
    std::vector<Value> v(ops.size()+1);v[0]=std::move(input);auto u=uses(ops);
    for(size_t j=0;j<ops.size();j++){
        const auto& o=ops[j];
        if(o.kind==Kind::Add)v[j+1]=add(o,v[o.a],v[o.b]);
        else if(o.kind==Kind::Poly)v[j+1]=poly(o,v[o.a]);
        else v[j+1]=linear(o,v[o.a]);
        callback(o,v[j+1]);
        if(--u[o.a]==0)v[o.a]=Value{};
        if(o.b>=0&&--u[o.b]==0)v[o.b]=Value{};
    }
    return std::move(v.back());
}
}
