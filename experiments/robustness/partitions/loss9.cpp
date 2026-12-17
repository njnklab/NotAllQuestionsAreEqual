// Fixed-sum log score and analytic tilt gradient for the 9-item inner training.
// g++ -std=c++17 -O3 -march=native -fPIC -shared loss9.cpp -o libstable.so
#include <cmath>
#include <cstdint>
#include <algorithm>
extern "C" int evaluate(const int N,const int B, const int K, const float *h,
             const int64_t *y,const float *li, const float *lm,
             const float *base, float *lp,float *grad){
    constexpr int J=9,L=28;
    double a[8][J][4], mix[8];
    for(int k=0;k<K;k++){
        mix[k]=std::exp((double)lm[k]);
        for(int j=0;j<J;j++)
           for(int c=0;c<4;c++)
              a[k][j][c]=std::exp((double)li[4*(k*J+j)+c]);
    }
    for(int i=0;i<B*N;i++){
        const int64_t* q=y+J*(i%N); const float *v=h+i*J;
        double ener=0, z=0, g[J]={},ex[J][4]; int total=0;
        // Adding a common slope to h leaves conditional probabilities unchanged.
        // At this order statistic, an unconstrained mode also has the requested sum.
        // Centre each item's weights so no exponential can overflow.
        double sorted[J];
        for(int j=0;j<J;j++){ sorted[j]=v[j]; total+=q[j]; }
        std::sort(sorted,sorted+J);
        double pivot=sorted[J-1-std::min(J-1,total/3)];
        for(int j=0;j<J;j++){
            double hval=(double)v[j]-pivot;
            double t=std::exp(-std::abs(hval));
            int a=(hval>0)?3:0, b=(a==3)?-1:1;
            ex[j][a]=1; ex[j][a+b]=t; ex[j][a+2*b]=t*t; ex[j][a+3*b]=t*t*t;
            ener+=(q[j]-a)*hval;
        }
        for(int k=0;k<K;k++){
            double F[J+1][L+6]={}, W[J][4];
            F[0][3]=mix[k];
            for (int j=0;j<J;j++){
                for(int c=0;c<4;c++) W[j][c]=ex[j][c]*a[k][j][c];
                const double* f=F[j]+3; double* u=F[j+1]+3;
                for(int r=0;r<=std::min(total,3*(j+1));r++)
                   u[r]=f[r]*W[j][0]+f[r-1]*W[j][1]+f[r-2]*W[j][2]+f[r-3]*W[j][3];
            }
            z+=F[J][3+total];
            double A[2][L+3]={}; A[J%2][total]=1;
            for(int j=J-1;j>=0;j--){
                const double* f=F[j]+3; double* up=A[(j+1)%2]; double* dst=A[j%2];
                double acc=0.;
                const double w0=W[j][0], w1=W[j][1], w2=W[j][2], w3=W[j][3];
                for(int r=0;r<=std::min(total,3*j);r++){
                    const double b1=up[r+1]*w1,b2=up[r+2]*w2,b3=up[r+3]*w3;
                    dst[r]=up[r]*w0+b1+b2+b3;
                    acc+=f[r]*(b1+2*b2+3*b3);
                }
                g[j]+=acc;
            }
        }
        if(!(z>0 && std::isfinite(z)))return 1;
        lp[i]=base[i%N]+ener-std::log(z);
        for(int j=0;j<J;j++)grad[i*J+j]=q[j]-g[j]/z;
    }
    return 0;
}
