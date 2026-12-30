/* Optional acceleration for paired.py. No file I/O. Positions are sorted in
   ascending score order. 'end' marks the last index of each tied group. */
#include <cstdint>
#include <limits>
extern "C" void ranked(const int n, const int learners, const int replicates,
                       const int32_t *cluster, const uint8_t *label,
                       const uint8_t *end, const int32_t *multiplicity, double *out) {
    #pragma omp parallel for schedule(static)
    for (int r=0;r<replicates;++r) {
        const int32_t* w = multiplicity + int64_t(r)*learners;
        double pos=0,neg=0,numer=0,pt=0,nt=0;
        for (int i=0;i<n;++i) {
            int count=w[cluster[i]], y=label[i];
            pt+=count*y;
            nt+=count*(1-y);
            if (end[i]) {
                numer+=pt*(neg+0.5*nt);
                pos+=pt;
                neg+=nt;
                pt=0;
                nt=0;
            }
        }
        out[r]=(pos==0 || neg==0) ? std::numeric_limits<double>::quiet_NaN() : numer/(pos*neg);
    }
}
