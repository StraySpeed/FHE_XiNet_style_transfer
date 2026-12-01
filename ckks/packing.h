#pragma once
#include "model.h"
#include <set>

namespace fx {
constexpr int SIDE=128,SLOTS=32768;
inline int mod(int x){x%=SLOTS;return x<0?x+SLOTS:x;}
struct Layout{
    Shape shape;int stride;
    explicit Layout(Shape s):shape(s),stride(SIDE/s.h){check(s.h==32||s.h==64||s.h==128,"Unsupported spatial shape");}
    int pos(int c,int r,int x)const{
        int phases=stride*stride;
        return (c/phases)*SIDE*SIDE+(r*stride+(c%phases)/stride)*SIDE+x*stride+c%stride;
    }
    int chunks()const{return (pos(shape.c-1,shape.h-1,shape.h-1)+SLOTS)/SLOTS;}
};
using Packed=std::vector<Vec>;
inline Packed pack(const Vec& x,Shape s){
    check(int(x.size())==s.count(),"Pack shape mismatch");Layout l(s);Packed y(l.chunks(),Vec(SLOTS));
    for(int c=0;c<s.c;c++)for(int r=0;r<s.h;r++)for(int k=0;k<s.h;k++){int p=l.pos(c,r,k);y[p/SLOTS][p%SLOTS]=x[(c*s.h+r)*s.h+k];}
    return y;
}
inline Vec unpack(const Packed& x,Shape s){Layout l(s);Vec y(s.count());check(int(x.size())==l.chunks(),"Unpack chunks mismatch");
    for(int c=0;c<s.c;c++)for(int r=0;r<s.h;r++)for(int k=0;k<s.h;k++){int p=l.pos(c,r,k);y[(c*s.h+r)*s.h+k]=x[p/SLOTS][p%SLOTS];}
    return y;
}
inline Vec rotate(const Vec& x,int k){Vec y(SLOTS);for(int j=0;j<SLOTS;j++)y[j]=x[mod(j+k)];return y;}
inline std::pair<int,int> bsgs(int k){int b=k%SIDE;if(b>=SIDE/2)b-=SIDE;return {mod(b),mod(k-b)};}

struct Term{int channel,r0,r1,rs,c0,c1,cs;double value;};
using Diags=std::map<int,std::vector<Term>>;
struct Program{
    Op op;std::vector<std::vector<Diags>> blocks;
    explicit Program(const Op& o,const Weights& weights):op(o){
        Layout li(o.in),lo(o.out);blocks.resize(lo.chunks(),std::vector<Diags>(li.chunks()));
        auto term=[&](int co,int ci,int ri,int xi,int ro,int xo,Term t){
            if(t.value==0)return;
            int po=lo.pos(co,ro,xo),pi=li.pos(ci,ri,xi),k=mod(pi-po);
            blocks[po/SLOTS][pi/SLOTS][k].push_back(t);
        };
        if(o.kind==Kind::Conv){
            const auto& w=weights.at(o.weight+".weight").data;int k=o.kernel,p=k/2,h=o.out.h;
            for(int co=0;co<o.out.c;co++)for(int ci=0;ci<o.in.c;ci++)for(int ky=0;ky<k;ky++)for(int kx=0;kx<k;kx++){
                int dy=ky-p,dx=kx-p,r0=std::max(0,-dy),r1=std::min(h,h-dy),c0=std::max(0,-dx),c1=std::min(h,h-dx);
                term(co,ci,r0+dy,c0+dx,r0,c0,{co,r0,r1,1,c0,c1,1,w[((co*o.in.c+ci)*k+ky)*k+kx]});
            }
        }else if(o.kind==Kind::Pool){
            for(int c=0;c<o.out.c;c++)for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
                term(c,c,dy,dx,0,0,{c,0,o.out.h,1,0,o.out.h,1,.25});
        }else if(o.kind==Kind::Up){
            for(int c=0;c<o.out.c;c++)for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
                term(c,c,0,0,dy,dx,{c,dy,o.out.h,2,dx,o.out.h,2,1.});
        }else throw std::runtime_error("Program expects linear operator");
    }
    Vec diagonal(const std::vector<Term>& terms,int giant=0)const{
        Layout l(op.out);Vec d(SLOTS);
        for(auto& t:terms)for(int r=t.r0;r<t.r1;r+=t.rs)for(int c=t.c0;c<t.c1;c+=t.cs)
            d[mod(l.pos(t.channel,r,c)+giant)]+=t.value;
        return d;
    }
    std::set<int> rotations()const{
        std::set<int> r;for(auto& row:blocks)for(auto& block:row)for(auto& item:block){auto [b,g]=bsgs(item.first);if(b)r.insert(b);if(g)r.insert(g);}return r;
    }
    size_t diagonals()const{size_t n=0;for(auto& row:blocks)for(auto& block:row)n+=block.size();return n;}
};
using Programs=std::map<std::string,Program>;
inline Programs programs(const std::vector<Op>& ops,const Weights& weights){
    Programs p;for(auto& op:ops)if(op.kind==Kind::Conv||op.kind==Kind::Pool||op.kind==Kind::Up)p.emplace(op.name,Program(op,weights));return p;
}
inline Vec channel_values(const Vec& coefficients,Shape s,int chunk){
    Layout l(s);check(int(coefficients.size())==s.c,"Coefficient shape mismatch");Vec v(SLOTS);
    for(int c=0;c<s.c;c++)if(l.pos(c,0,0)/SLOTS==chunk){
        for(int r=0;r<s.h;r++)for(int k=0;k<s.h;k++)v[l.pos(c,r,k)%SLOTS]=coefficients[c];
    }
    return v;
}
inline Packed packed_linear(const Program& p,const Weights& w,const Packed& x){
    Packed out(p.blocks.size(),Vec(SLOTS));
    for(size_t o=0;o<p.blocks.size();o++){
        std::map<int,Vec> giants;
        for(size_t i=0;i<x.size();i++){
            std::map<int,Vec> babies;
            for(auto& item:p.blocks[o][i]){
                auto [b,g]=bsgs(item.first);if(!babies.count(b))babies.emplace(b,rotate(x[i],b));
                if(!giants.count(g))giants.emplace(g,Vec(SLOTS));
                auto d=p.diagonal(item.second,g);auto& dst=giants.at(g);auto& src=babies.at(b);
                for(int j=0;j<SLOTS;j++)dst[j]+=d[j]*src[j];
            }
        }
        for(auto& item:giants)for(int j=0;j<SLOTS;j++)out[o][j]+=item.second[mod(j+item.first)];
        if(p.op.kind==Kind::Conv){auto bias=channel_values(w.at(p.op.weight+".bias").data,p.op.out,o);for(int j=0;j<SLOTS;j++)out[o][j]+=bias[j];}
    }
    return out;
}
inline Packed packed_poly(const Op& op,const Weights& w,const Packed& x){
    Packed y=x;
    for(size_t i=0;i<x.size();i++){
        auto a=channel_values(w.at(op.weight+".a").data,op.out,i),b=channel_values(w.at(op.weight+".b").data,op.out,i),c=channel_values(w.at(op.weight+".c").data,op.out,i);
        for(int j=0;j<SLOTS;j++)y[i][j]=(a[j]*x[i][j]+b[j])*x[i][j]+c[j];
    }return y;
}
inline Packed packed_add(const Packed& a,const Packed& b){check(a.size()==b.size(),"Packed add mismatch");Packed out=a;for(size_t i=0;i<a.size();i++)for(int j=0;j<SLOTS;j++)out[i][j]+=b[i][j];return out;}
}
