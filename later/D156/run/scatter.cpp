// Single-thread CPU implementation of D36 R2/R3 fit3 (mode 'both') and fit_safe.
// Same grid, 13-proposal coordinate updates, likelihood, mixture posterior,
// stopping rule and alternative starts. No truncation of the ordered paths.
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>
#include <utility>
#include <limits>
#include <xmmintrin.h>
using namespace std;
namespace {
using vd=vector<double>;
using Pair=pair<double,double>;
struct Cache {
    vd grid, weight;
    map<Pair,map<int,vd>> table;
    size_t nrows=0;
    Cache(){
        for(int i=1;i<=100;i++) grid.push_back(i);
        while(grid.back()<1300) grid.push_back(grid.back()*1.01);
        for(double s:grid) weight.push_back(s<=100?1./s:0.01);
    }
    static double Phi(double z){
        // Branches give exactly 0 and 1 in double precision.
        if(z>9) return 1.;
        if(z< -40) return 0.;
        return .5*erfc(-z/sqrt(2.));
    }
    void core(const vd &sd, int t, vd &p){
        if(!p.empty()) return;
        ++nrows; p.resize(grid.size());
        for(size_t j=0;j<p.size();++j){
            double delta=t-grid[j];
            p[j]=Phi((delta+.5)/sd[j])-Phi((delta-.5)/sd[j]);
        }
    }
} cache;
struct Fit { double ll,e,d,l,h; };
struct Model {
    int k,n;
    int retries=0;
    vector<int> values, rows;
    vd lo,hi,E,b,a,pre;
    Model(int m,const int* x):k(cache.grid.size()), n(m), a(k), b(k), pre(n*k) {
        map<int,int> index;
        for(int i=0;i<n;i++){
            int t=x[i];
            if(!index.count(t)){
                index[t]=values.size(); values.push_back(t);
                for(double s:cache.grid){
                    lo.push_back(t<s?1./s:0.);
                    hi.push_back(t>s && t<=2*s?1./s:0.);
                }
            }
            rows.push_back(index[t]*k);
        }
        E.resize(values.size()*k);
    }
    // Fallback for a later enormous count after a long run of small ones.
    // The scores E are unchanged. Only the path weights need wider range.
    Fit extended(double e,double d,double l,double h,bool post){
        ++retries;
        using L=long double;
        vector<L> p(k,1), saved(post?n*k:0), q(k,1);
        L ll=0., low=0.,high=0.;
        for(int i=0;i<n;++i){
            if(i){ L z=0; for(int j=k-1;j>=0;--j){z+=p[j];p[j]=z;} }
            if(post)copy(p.begin(),p.end(),saved.begin()+i*k);
            L tot=0;
            for(int j=0;j<k;j++){p[j]*=E[rows[i]+j];tot+=p[j];}
            ll+=logl(tot);
            for(auto &v:p) v/=tot;
        }
        if(post)for(int i=n-1;i>=0;i--){
            int w=rows[i];L ls=0,hs=0,tot=0,z=0;
            for(int j=0;j<k;j++){
                L h0=saved[i*k+j]*q[j];
                tot+=h0*E[w+j];ls+=h0*cache.weight[j]*lo[w+j];hs+=h0*cache.weight[j]*hi[w+j];
                z+=q[j]*E[w+j];q[j]=z;
            }
            for(auto &v:q) v/=z;
            low+=l*ls/tot; high+=h*hs/tot;
        }
        return {double(ll),e,d,double(low/n),double(high/n)};
    }
    Fit pass(double e,double d,double l,double h,bool post){
        if(cache.nrows>60000){cache.table.clear();cache.nrows=0;}
        auto &tb=cache.table[{e,d}]; vd sd(k);
        for(int j=0;j<k;j++){
            double s=cache.grid[j]; sd[j]=sqrt(e*s+(d*s)*(d*s));
        }
        for(int i=0;i<(int)values.size();i++){
            int t=values[i]; vd &core=tb[t]; cache.core(sd,t,core);
            int w=i*k;
            for(int j=0;j<k;j++) E[w+j]=((1.-l-h)*core[j]+l*lo[w+j]+h*hi[w+j])*cache.weight[j];
        }
        double ll=0;
        // a is normalized after each forward step; pre is the incoming mass.
        fill(a.begin(),a.end(),1.);
        for(int i=0;i<n;i++){
            if(i){ double z=0; for(int j=k-1;j>=0;--j){z+=a[j];a[j]=z;} }
            if(post) copy(a.begin(),a.end(),pre.begin()+i*k);
            const auto f=&E[rows[i]];
            double total=0.;
            for(int j=0;j<k;j++){ a[j]*=f[j]; total+=a[j]; }
            if(!(total>1.e-140)) return extended(e,d,l,h,post);
            ll+=log(total);
            for(int j=0;j<k;j++) a[j]/=total;
        }
        double low=0,high=0;
        if(post){
            fill(b.begin(),b.end(),1.);
            for(int i=n-1;i>=0;--i){
                int w=rows[i]; double lsum=0.,hsum=0.,tot=0.,z=0.;
                for(int j=0;j<k;j++){
                    double h0=pre[i*k+j]*b[j];
                    tot+=h0*E[w+j];
                    double mass=h0*cache.weight[j];
                    lsum+=mass*lo[w+j]; hsum+=mass*hi[w+j];
                    z+=b[j]*E[w+j]; b[j]=z;
                }
                if(!(z>1.e-140 && tot>1.e-140)) return extended(e,d,l,h,post);
                for(int j=0;j<k;j++) b[j]/=z;
                low+=l*lsum/tot; high+=h*hsum/tot;
            }
        }
        return {ll,e,d,low/n,high/n};
    }
    Fit fit(double e,double d){
        double l=.12,h=.02,last=-numeric_limits<double>::infinity();
        const vd wide={.5,.7,1.,1.4,2.},fine={.75,.87,1.,1.15,1.33};
        for(int it=0;it<8;it++){
            const auto &sc=(it<2?wide:fine);
            Fit best={-numeric_limits<double>::infinity(),e,d,0.,0.};
            auto test=[&](double u,double v){Fit f=pass(u,v,l,h,false); if(f.ll>best.ll) best=f;};
            for(double r:sc) test(min(.9,e*r),d);
            for(double r:sc) if(r!=1.) test(e,max(.001,d*r));
            for(double r:sc) if(r!=1.) test(min(.9,e*r),max(.001,d/r));
            e=best.e; d=best.d;
            Fit res=pass(e,d,l,h,true);
            double nl=max(.0001,res.l), nh=max(.0001,res.h);
            bool done=abs(res.ll-last)<.02 && abs(nl-l)<.002;
            last=res.ll;l=nl;h=nh;
            if(done) break;
        }
        return {pass(e,d,l,h,false).ll,e,d,l,h};
    }
};
}
extern "C" void fit_d36(int n, const int *x, int real, double *out){
    unsigned int saved_mxcsr=_mm_getcsr();
    _mm_setcsr(saved_mxcsr|0x8040); // Flush subnormal doubles; tiny path sums trigger extended above.
    Model m(n,x); Fit f=m.fit(.05,.03);
    auto check=[&](double e,double d){Fit p=m.fit(e,d);if(p.ll>f.ll)f=p;};
    if(real){check(.02,.06);check(.2,.01);}
    else if(f.l>.2){check(.15,.03);check(.1,.06);check(.3,.02);}
    out[0]=f.e+14*(f.d*f.d);out[1]=f.ll;out[2]=f.e;out[3]=f.d;out[4]=f.l;out[5]=f.h;
    out[6]=m.retries;
    _mm_setcsr(saved_mxcsr);
}
