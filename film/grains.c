/* Loose colour as single grains: they fly, fall, lie on the floor, and feet shove and throw them. Metres on the doll, z up.
   One thread and a fixed order: the same input gives the same grains, bit for bit. */
#include <math.h>
#define TOE .0042f      /* how far from the line heel-toe a foot reaches */
#define GRAVITY .9f     /* not 9.8: at this size a real splash is 8 mm high and gone after two pictures */

/* f0, f1: nf feet at the start and end of the picture, each heel x y z, toe x y z */
void grains_step(int n, float *x, float *v, const float *r, int nf, const float *f0, const float *f1, int nsub, float dt) {
    float h = dt / nsub, air = 1 / (1 + 3 * h);
    for (int s = 1; s <= nsub; s++) {
        for (int i = 0; i < n; i++) {
            float *p = x + 3*i, *u = v + 3*i;
            for (int f = 0; f < nf; f++) {
                const float *a = f0 + 6*f, *b = f1 + 6*f; float q[6], go[3];
                for (int m = 0; m < 6; m++) q[m] = a[m] + (b[m] - a[m]) * s / nsub;
                if ((q[2] < q[5] ? q[2] : q[5]) > p[2] + .001f) continue;               /* the sole is above it */
                float ex = q[3] - q[0], ey = q[4] - q[1], t = ((p[0]-q[0])*ex + (p[1]-q[1])*ey) / (ex*ex + ey*ey + 1e-12f);
                t = t < 0 ? 0 : t > 1 ? 1 : t; float nx = p[0] - q[0] - t*ex, ny = p[1] - q[1] - t*ey, d = sqrtf(nx*nx + ny*ny);
                if (d >= TOE || p[2] > q[2] + .004f) continue;
                if (d < 1e-6f) { float l = sqrtf(ex*ex + ey*ey) + 1e-12f; nx = -ey / l; ny = ex / l; } else { nx /= d; ny /= d; }
                for (int m = 0; m < 3; m++) go[m] = (.5f * (b[m] + b[m+3]) - .5f * (a[m] + a[m+3])) / dt;          /* how the foot moves */
                p[0] += (TOE - d) * nx; p[1] += (TOE - d) * ny;
                float speed = sqrtf(go[0]*go[0] + go[1]*go[1] + go[2]*go[2]); speed = speed > .15f ? .15f : speed;
                if (speed > .01f) { u[0] = .7f * go[0] + .5f * speed * nx; u[1] = .7f * go[1] + .5f * speed * ny; u[2] = .4f * speed; }
            }
            if (p[2] <= r[i] && u[0] == 0 && u[1] == 0 && u[2] <= 0) { p[2] = r[i]; u[2] = 0; continue; }          /* lies */
            u[2] -= GRAVITY * h; for (int m = 0; m < 3; m++) { u[m] *= air; p[m] += u[m] * h; }
            if (p[2] <= r[i]) { p[2] = r[i]; u[2] = 0; u[0] *= .6f; u[1] *= .6f; if (u[0]*u[0] + u[1]*u[1] < 4e-5f) u[0] = u[1] = 0; }
        }
    }
}
