// EXP-02R. Strict FP32 reference for many small perturbations of the same input.
// clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -dynamiclib ...
#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
constexpr int ticks=1920, delay=18, ninput=21, npulses=126, reload=22;
using Event = std::pair<int,int>;
struct Params {float dv,dg,couple,term,rest,threshold,syn,ext;};
struct Context {
    int n;
    const int *ptr,*dst,*orig,*weight,*target;
    Params c;
    std::vector<int> index, id, release, diff;
    std::vector<float> voltage, conductance;
    std::array<float,ticks+1> resting;
    int active;

    Context(int n,const int* ptr,const int* dst,const int* orig,const int* weight,
            const int* target,const float* p):
        n(n),ptr(ptr),dst(dst),orig(orig),weight(weight),target(target),
        c{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]},
        index(n,-1),id(n),release(n),diff(n),voltage(n),conductance(n),active(0) {
        // Even the unperturbed rest voltage drifts slightly due to float32 rounding.
        resting[0]=c.rest;
        for(int t=0;t<ticks;t++) resting[t+1]=c.term+resting[t]*c.dv;
    }

    int insert(int cell,int tick) {
        int j=active++;
        id[j]=cell; index[cell]=j; voltage[j]=resting[tick];
        conductance[j]=0; release[j]=0; diff[j]=0;
        return j;
    }

    // Each silent neuron starts in a compact array at its first incoming event.
    // No anatomical cut or activity cutoff. CSR rows use global pack indices.
    void simulate(const int *stim,std::vector<Event>& ev) {
        for(int j=0;j<active;j++) index[id[j]]=-1;
        active=0; ev.clear();
        for(int i=0;i<ninput;i++) insert(target[i],0);
        size_t head=0;
        int pulse=0;
        for(int t=0;t<ticks;t++) {
            auto * __restrict v=voltage.data();
            auto * __restrict g=conductance.data();
            auto * __restrict r=release.data();
            int fired=0;
            // Refractory cells have reset values. Their state is held until release.
            #pragma clang loop vectorize(enable)
            for(int j=0;j<active;j++) {
                float nv=c.term+(g[j]*c.couple+v[j]*c.dv);
                v[j]=(t>=r[j])?nv:c.rest;
                g[j]=g[j]*c.dg;
                fired |= (v[j]>c.threshold);
            }
            if(fired) {
                for(int j=0;j<active;j++) if(v[j]>c.threshold) {
                    ev.emplace_back(t,id[j]);
                    v[j]=c.rest; g[j]=0;
                    r[j]=t+(j<ninput ? 1:reload);
                }
            }
            // Cells that just fired discard arrivals, including a simultaneous pulse.
            // At release, and only then, they accept new arrivals again.
            if(head<ev.size() && ev[head].first==t-delay) {
                std::vector<int> touched;
                do {
                    int src=ev[head++].second;
                    for(int e=ptr[src];e<ptr[src+1];e++) {
                        int i=dst[e],j=index[i];
                        if(j<0) j=insert(i,t+1);
                        if(t<r[j]) continue;
                        if(diff[j]==0) touched.push_back(j);
                        diff[j]+=weight[e];
                    }
                } while(head<ev.size() && ev[head].first==t-delay);
                for(int j:touched) {
                    if(diff[j]!=0) g[j]+=float(diff[j])*c.syn;
                    diff[j]=0;
                }
            }
            while(pulse<npulses && stim[2*pulse]==t) {
                int j=stim[2*pulse+1];pulse++;
                if(t>=r[j]) v[j]+=c.ext;
            }
        }
        std::sort(ev.begin(),ev.end());
    }
};
}

// The trusted Python driver checks input shapes, row bounds, and weight indices.
// One model per call. Per-worker buffers are never shared across Python threads.
extern "C" int replay(int n,const int* ptr,const int* dst,const int* orig,
    const int* weight,const int* target,const float* p,int trials,const int* stimuli,
    int capacity,int* output,int* cuts) {
    Context state(n,ptr,dst,orig,weight,target,p);
    std::vector<Event> events;
    cuts[0]=0;
    for(int i=0;i<trials;i++){
        state.simulate(stimuli+2*npulses*i,events);
        if(events.size()>size_t(capacity-cuts[i]))return -1;
        int k=cuts[i];
        for(auto [t,j]:events){ output[2*k]=t;output[2*k+1]=j;k++; }
        cuts[i+1]=k;
    }
    return 0;
}
