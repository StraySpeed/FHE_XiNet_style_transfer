#include "rotation_basis.h"
#include "../../ckks/io.h"
using namespace keytrial;

// Extract the exact rotation schedule of the preserved streamed server. The
// cost probe estimates scheduling costs only; full-model runs validate them.
int main(int argc,char** argv){try{
    check(argc==3,"Usage: xinet_rotation_schedule WEIGHTS NEW_OUTPUT");
    omp_set_dynamic(0);omp_set_num_threads(2);
    check(OpenFHEParallelControls.GetMachineThreads()==2,"Set OMP_NUM_THREADS=2");
    fs::path out=argv[2];check(!fs::exists(out),"New output required");fs::create_directories(out);
    auto w=load(argv[1]);auto ops=graph();auto plans=programs(ops,w);
    std::vector<unsigned> levels(ops.size()+1);std::set<unsigned> used_levels;size_t logical=0;
    std::ofstream trace(out/"schedule.jsonl");
    auto emit=[&](const Op& o,const char* kind,unsigned level,const std::vector<int>& indices){
        if(indices.empty())return;
        used_levels.insert(level);logical+=indices.size();
        trace<<"{\"stage\":\""<<o.name<<"\",\"kind\":\""<<kind<<"\",\"level\":"<<level<<",\"indices\":[";
        for(size_t i=0;i<indices.size();i++){if(i)trace<<',';trace<<indices[i];}trace<<"]}\n";
    };
    for(size_t j=0;j<ops.size();j++){
        const auto& o=ops[j];unsigned level=levels[o.a];
        if(o.kind==Kind::Poly){levels[j+1]=level+2;continue;}
        if(o.kind==Kind::Add){levels[j+1]=std::max(level,levels[o.b]);continue;}
        const auto& p=plans.at(o.name);size_t inputs=p.blocks[0].size();
        for(size_t i=0;i<inputs;i++){
            std::set<int> needed;for(auto& row:p.blocks)for(auto& item:row[i]){
                int baby=bsgs(item.first).first;if(baby)needed.insert(baby);
            }
            emit(o,"batch",level,{needed.begin(),needed.end()});
        }
        for(auto& row:p.blocks){
            std::set<int> giants;for(auto& block:row)for(auto& item:block)giants.insert(bsgs(item.first).second);
            for(int giant:giants)if(giant)emit(o,"single",level+1,{giant});
        }
        levels[j+1]=level+1;
    }
    trace.close();check(logical==946&&levels.back()==29,"Schedule differs from full model");
    fxgpu::Backend b;b.setup(basis13());
    Vec input(SLOTS);for(int i=0;i<SLOTS;i++)input[i]=.2*std::sin(i*.013);
    std::ofstream costs(out/"costs.jsonl");costs<<std::setprecision(17);
    for(unsigned level:used_levels){
        auto x=b.encrypt(input,level);auto digits=b.precompute(x);
        for(int trial=-1;trial<3;trial++){
            auto start=Clock::now();{auto d=b.precompute(x);}double hoist=seconds(start);
            start=Clock::now();{auto r=b.fast_rotate(x,128,digits);}double fast=seconds(start);
            start=Clock::now();{auto r=b.rotate(x,128);}double single=seconds(start);
            if(trial>=0)costs<<"{\"level\":"<<level<<",\"trial\":"<<trial<<",\"hoist_seconds\":"<<hoist<<",\"fast_seconds\":"<<fast<<",\"single_seconds\":"<<single<<"}\n";
        }
        costs.flush();std::cout<<"PROFILE level="<<level<<std::endl;
    }
    std::cout<<"SCHEDULE rotations="<<logical<<" levels="<<used_levels.size()<<std::endl;
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
