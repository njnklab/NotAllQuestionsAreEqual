// Fixed-sum log score and analytic tilt gradient for the 8-item simulation.
// g++ -std=c++17 -O3 -march=native -fPIC -shared polynomial.cpp -o libpoly.so
#include <cmath>
#include <cstdint>
#include <algorithm>
extern "C" int evaluate(const int N,const int B, const float *h,
             const int64_t *y,const float *li, const float *lm,
             const float *base, float *lp,float *grad){
    constexpr int J=8,K=2,L=25;
    double a[K][J][4], mix[K];
    for(int k=0;k<K;k++){
        mix[k]=std::exp((double)lm[k]);
        for(int j=0;j<J;j++)
           for(int c=0;c<4;c++)
              a[k][j][c]=std::exp((double)li[4*(k*J+j)+c]);
    }
    for(int i=0;i<B*N;i++){
        const int64_t* q=y+J*(i%N); const float *v=h+i*J;
        double ener=0, z=0, g[J]={},ex[J][4]; int total=0;
        for(int j=0;j<J;j++){
            if(q[j]<0 || q[j]>3) return 2;
            if(std::abs(v[j])>26) return 1; // fallback to log domain for extreme shifts
            double t=std::exp((double)v[j]);
            ex[j][0]=1; ex[j][1]=t; ex[j][2]=t*t; ex[j][3]=t*t*t;
            total+=q[j]; ener+=q[j]*v[j];
        }
        // F[j,r] is the partial score polynomial coefficient after j items.
        // A three-cell left pad handles terms with negative indices.
        for(int k=0;k<K;k++){
            double F[J+1][L+6]={}, W[J][4];
            F[0][3]=mix[k];
            for (int j=0;j<J;j++){
                for(int c=0;c<4;c++) W[j][c]=ex[j][c]*a[k][j][c];
                const double* f=F[j]+3; double* u=F[j+1]+3;
                for(int r=0;r<=3*(j+1);r++)
                   u[r]=f[r]*W[j][0]+f[r-1]*W[j][1]+f[r-2]*W[j][2]+f[r-3]*W[j][3];
            }
            z+=F[J][3+total];
            // Reverse derivatives from the observed sum through the recurrence.
            double A[2][L+3]={}; A[J%2][total]=1;
            for(int j=J-1;j>=0;j--){
                const double* f=F[j]+3; double* up=A[(j+1)%2]; double* dst=A[j%2];
                double acc=0.;
                const double w0=W[j][0], w1=W[j][1], w2=W[j][2], w3=W[j][3];
                for(int r=0;r<=3*j;r++){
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
