#pragma once
#include "backend.h"

namespace fxgpu {
template<class Engine>
class BasicServer {
    Engine& b;
    const Weights& w;
    const Programs& programs;
    size_t tile_limit;
public:
    Meter meter;
    Counts counts;
    size_t maximum_prepared_plaintexts=0;
    BasicServer(Engine& backend,const Weights& weights,const Programs& plans,size_t tile)
      :b(backend),w(weights),programs(plans),tile_limit(tile),meter(backend){check(tile>0&&tile<=16,"Tile must be 1..16");}

    PT constant(const Vec& v,unsigned level){PT p;meter.prepare([&]{p=b.encode(v,level);});counts.encode++;
        meter.phase("weight_upload",[&]{b.upload(p);});return p;}

    Encrypted linear(const Op& op,const Encrypted& input){
        const auto& p=programs.at(op.name);unsigned level=input.at(0)->GetLevel();
        std::vector<std::map<int,CT>> babies(input.size());
        meter.phase("rotations_and_add",[&]{
            for(size_t i=0;i<input.size();i++){
                check(input[i]->GetLevel()==level&&input[i]->GetNoiseScaleDeg()==1,"Linear input metadata mismatch");
                std::set<int> needed;for(auto& row:p.blocks)for(auto& item:row[i])needed.insert(bsgs(item.first).first);
                std::vector<int32_t> steps;
                for(int step:needed){if(step==0)babies[i][step]=input[i];else steps.push_back(step);}
                auto rotated=b.fast_rotations(input[i],steps);
                for(size_t j=0;j<steps.size();j++){babies[i][steps[j]]=std::move(rotated[j]);counts.rotate++;}
            }
        });
        Encrypted out(p.blocks.size());
        for(size_t o=0;o<p.blocks.size();o++){
            struct Work{size_t source;int baby;const std::vector<Term>* terms;};
            std::map<int,std::vector<Work>> groups;
            for(size_t i=0;i<input.size();i++)for(auto& d:p.blocks[o][i]){auto [baby,giant]=bsgs(d.first);groups[giant].push_back({i,baby,&d.second});}
            for(auto& [giant,items]:groups){
                CT sum;
                for(size_t start=0;start<items.size();start+=tile_limit){
                    const size_t end=std::min(items.size(),start+tile_limit);
                    std::vector<PT> tile;tile.reserve(end-start);
                    meter.prepare([&]{for(size_t j=start;j<end;j++){tile.push_back(b.encode(p.diagonal(*items[j].terms,giant),level));counts.encode++;}});
                    maximum_prepared_plaintexts=std::max(maximum_prepared_plaintexts,tile.size());
                    meter.load(tile);
                    meter.phase("multiply_add",[&]{for(size_t j=start;j<end;j++){const auto& a=items[j];b.madd(sum,babies[a.source].at(a.baby),tile[j-start]);counts.ctpt++;}});
                    meter.phase("release",[&]{tile.clear();});
                }
                meter.phase("rescale",[&]{b.rescale(sum);counts.rescale++;});
                meter.phase("rotations_and_add",[&]{if(giant){sum=b.rotate(sum,giant);counts.rotate++;}if(out[o])b.add_inplace(out[o],sum);else out[o]=std::move(sum);});
            }
            if(op.kind==Kind::Conv){
                PT pt;meter.prepare([&]{pt=b.encode(channel_values(w.at(op.weight+".bias").data,op.out,o),level+1);});counts.encode++;
                meter.phase("weight_upload",[&]{b.upload(pt);});meter.phase("bias",[&]{b.add_plain(out[o],pt);});
            }
            check(out[o]->GetLevel()==level+1&&out[o]->GetNoiseScaleDeg()==1,"Linear output metadata mismatch: "+op.name);
        }
        return out;
    }

    Encrypted polynomial(const Op& op,const Encrypted& x){
        Encrypted out(x.size());
        for(size_t i=0;i<x.size();i++){
            unsigned level=x[i]->GetLevel();std::vector<PT> coefficients;
            meter.prepare([&]{for(int k=0;k<3;k++){
                std::string suffix=k==0?".a":k==1?".b":".c";
                coefficients.push_back(b.encode(channel_values(w.at(op.weight+suffix).data,op.out,i),level+k));counts.encode++;}});
            meter.load(coefficients);maximum_prepared_plaintexts=std::max(maximum_prepared_plaintexts,coefficients.size());
            meter.phase("polynomial",[&]{
                auto ax=b.mult(x[i],coefficients[0]);counts.ctpt++;b.rescale(ax);counts.rescale++;
                b.add_plain(ax,coefficients[1]);out[i]=b.mult(ax,x[i]);counts.ctct++;b.rescale(out[i]);counts.rescale++;
                b.add_plain(out[i],coefficients[2]);
            });
            check(out[i]->GetLevel()==level+2&&out[i]->GetNoiseScaleDeg()==1,"Polynomial output metadata mismatch: "+op.name);
        }
        return out;
    }
    Encrypted add(const Op& op,const Encrypted& x,const Encrypted& y){
        check(x.size()==y.size(),"Skip shape mismatch");Encrypted out(x.size());
        meter.phase("skip",[&]{for(size_t i=0;i<x.size();i++){
            out[i]=b.add(x[i],y[i]);
            check(out[i]->GetLevel()==std::max(x[i]->GetLevel(),y[i]->GetLevel())&&out[i]->GetNoiseScaleDeg()==1,"Skip metadata mismatch: "+op.name);
        }});return out;
    }
};
// Preserve the production CPU/GPU API and default arithmetic path.
using Server = BasicServer<Backend>;
}
