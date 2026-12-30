// Weighted Wilcoxon numerator, half credit for ties. Each column is a
// learner resample. The caller supplies contiguous arrays in score order.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" void ranks(int n, int b, const int32_t *id, const int8_t *y,
                      const double *score, const double *w, const double *freq,
                      double *out) {
    constexpr int width = 64;
    for (int j=0; j<b; j+=width) {
        const int m=std::min(width,b-j);
        alignas(64) double pos[width]={}, neg[width]={}, win[width]={};
        alignas(64) double up[width], dn[width];
        for (int i=0; i<n; ) {
            int end=i+1;
            while (end<n && score[end]==score[i]) ++end;
            if (end==i+1) {
                auto a=freq+size_t(id[i])*b+j;
                double wi=w[i];
                if (y[i]) {
                    for (int t=0;t<m;++t) {
                        double v=wi*a[t];
                        win[t]+=neg[t]*v;
                        pos[t]+=v;
                    }
                } else {
                    for (int t=0;t<m;++t) neg[t]+=wi*a[t];
                }
            } else {
                std::fill_n(up,m,0.);
                std::fill_n(dn,m,0.);
                for (int k=i;k<end;++k) {
                    auto a=freq+size_t(id[k])*b+j;
                    double wi=w[k];
                    double *z=y[k]?up:dn;
                    for (int t=0;t<m;++t) z[t]+=wi*a[t];
                }
                for (int t=0;t<m;++t) {
                    win[t]+=(neg[t]+.5*dn[t])*up[t];
                    pos[t]+=up[t];
                    neg[t]+=dn[t];
                }
            }
            i=end;
        }
        for (int t=0;t<m;++t)
            out[j+t]=(pos[t] && neg[t])?win[t]/(pos[t]*neg[t]):NAN;
    }
}
