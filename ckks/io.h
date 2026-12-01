#pragma once
#include "encrypted.h"
#include <filesystem>
#include <iomanip>
#include <numeric>
#include <sstream>
namespace fs=std::filesystem;
using namespace fx;
using namespace lbcrypto;

void write_raw(const fs::path& path,const Vec& v){std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(double));check(bool(f),"Cannot save output");}
void error_json(std::ostream& out,const Vec& y,const Vec& reference){
    check(y.size()==reference.size(),"Metric size mismatch");double square=0,absolute=0,maximum=0;
    for(size_t j=0;j<y.size();j++){check(std::isfinite(y[j]),"Nonfinite output");double d=std::abs(y[j]-reference[j]);absolute+=d;square+=d*d;maximum=std::max(maximum,d);}
    double mse=square/y.size();
    out<<"{\"max_abs_normalized\":"<<maximum<<",\"max_abs_pixels\":"<<maximum*127.5
       <<",\"mae_pixels\":"<<absolute/y.size()*127.5<<",\"rmse_pixels\":"<<std::sqrt(mse)*127.5<<",\"mse_normalized\":"<<mse<<",\"psnr_db\":";
    if(mse>0)out<<10*std::log10(4/mse);else out<<"null";out<<"}";
}
inline std::set<int> all_rotations(const Programs& p){std::set<int> all;for(auto& kv:p){auto r=kv.second.rotations();all.insert(r.begin(),r.end());}return all;}
