// Independent integer pair counts. All buffers belong to the caller.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
struct Step {int learner, weight;};

// Each negative contributes two before a strictly higher positive.
// Inside a tie it contributes one before and one after the positives.
std::vector<Step> visits(int n,const int* owner,const int* positive,const double* score){
    std::vector<Step> v;
    v.reserve(2*n);
    for(int i=0,j;i<n;i=j){
        j=i+1;
        while(j<n && score[j]==score[i]) ++j;
        if(j==i+1){
            v.push_back({owner[i],positive[i]?0:2});
        }else{
            for(int pass=0;pass<3;++pass)
                for(int k=i;k<j;++k)
                    if(positive[k]==(pass==1)) v.push_back({owner[k],pass==1?0:1});
        }
    }
    return v;
}
}

// W is learner-major. The result is twice the weighted concordant count.
extern "C" void count_pairs(int n,const int* id,const int* y,const double* score,
                            int draws,const int* w,std::int64_t* result){
    const auto sequence=visits(n,id,y,score);
    constexpr int width=128;
    for(int a=0;a<draws;a+=width){
        const int count=std::min(width,draws-a);
        alignas(64) int neg[width]={};
        alignas(64) std::int64_t wins[width]={};
        for(const auto e: sequence){
            const int* weights=w+e.learner*draws+a;
            if(e.weight){
                for(int d=0;d<count;++d) neg[d]+=e.weight*weights[d];
            }else{
                for(int d=0;d<count;++d) wins[d]+=std::int64_t(neg[d])*weights[d];
            }
        }
        std::copy(wins,wins+count,result+a);
    }
}

// The alternative kernel indexes both learners explicitly. Sweep high to
// low and add the counts of higher positives to each negative's row.
extern "C" void pair_matrix(int n,const int* id,const int* y,const double* score,
                            int size,std::int64_t* result){
    std::vector<int> above(size);
    const auto sequence=visits(n,id,y,score);
    for(auto it=sequence.rbegin();it!=sequence.rend();++it){
        if(!it->weight){
            ++above[it->learner];
        }else{
            std::int64_t* row=result+std::int64_t(it->learner)*size;
            for(int j=0;j<size;++j) row[j]+=std::int64_t(it->weight)*above[j];
        }
    }
}
