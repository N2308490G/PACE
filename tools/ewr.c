/* EWR: exact window recombination of a closed walk under the global long-run AoI functional.
 * stdin: V ; then V lines "deg n1 n2 .." ; then V ints is_poi ; then L ; walk[L] ; then W tmax_s
 * stdout: cost L ; walk.  Cost(w) = sum_{PoI} sum_gaps g(g-1) / (2L); inf if a PoI is unvisited. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#define MAXV 700
#define MAXL 8192
int V, deg[MAXV], adj[MAXV][4], ispoi[MAXV], npoi;
short dist[MAXV][MAXV];
int L, w[MAXL], W;
int cand[64], bestc[64], bestlen;
double bestcost, curcost;
int firstv[MAXV], lastv[MAXV], stamp[MAXV], st = 0;
int tmp[MAXL];
int start_pos, endA, endB, wl;   /* window: positions start_pos+1 .. start_pos+W (cyclic) */
int outer[MAXL], nouter;          /* walk positions outside window, in order starting after window */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static double cost_seq(int *s, int n) {
    st++; long long tot = 0; int seen = 0;
    for (int t = 0; t < n; t++) {
        int v = s[t];
        if (!ispoi[v]) continue;
        if (stamp[v] != st) { stamp[v] = st; firstv[v] = t; seen++; }
        else { long long g = t - lastv[v]; tot += g * (g - 1); }
        lastv[v] = t;
    }
    if (seen < npoi) return 1e300;
    for (int t = 0; t < n; t++) { int v = s[t]; if (ispoi[v] && stamp[v] == st && firstv[v] == t) { long long g = firstv[v] + n - lastv[v]; tot += g * (g - 1); } }
    return (double)tot / (2.0 * n);
}

/* evaluate candidate interior cand[0..k-1]: sequence = outer (starts at endB ... ends at endA) + cand */
static void eval_cand(int k) {
    int n = 0;
    for (int i = 0; i < nouter; i++) tmp[n++] = outer[i];
    for (int i = 0; i < k; i++) tmp[n++] = cand[i];
    double c = cost_seq(tmp, n);
    if (c < bestcost - 1e-9) { bestcost = c; bestlen = k; memcpy(bestc, cand, sizeof(int) * k); }
}

static void dfs(int depth, int k, int cur) {
    if (depth == k) {
        for (int i = 0; i < deg[cur]; i++) if (adj[cur][i] == endB) { eval_cand(k); break; }
        return;
    }
    for (int i = 0; i < deg[cur]; i++) {
        int v = adj[cur][i];
        if (dist[v][endB] > k - depth) continue;   /* remaining interior k-depth-1 nodes + 1 step */
        cand[depth] = v;
        dfs(depth + 1, k, v);
    }
}

int main(void) {
    if (scanf("%d", &V) != 1 || V < 1 || V > MAXV) goto invalid_input;
    for (int i = 0; i < V; i++) {
        if (scanf("%d", &deg[i]) != 1 || deg[i] < 0 || deg[i] > 4) goto invalid_input;
        for (int k = 0; k < deg[i]; k++) {
            if (scanf("%d", &adj[i][k]) != 1 || adj[i][k] < 0 || adj[i][k] >= V) goto invalid_input;
        }
    }
    npoi = 0;
    for (int i = 0; i < V; i++) {
        if (scanf("%d", &ispoi[i]) != 1 || (ispoi[i] != 0 && ispoi[i] != 1)) goto invalid_input;
        npoi += ispoi[i];
    }
    if (npoi == 0 || scanf("%d", &L) != 1 || L < 1 || L > MAXL) goto invalid_input;
    for (int i = 0; i < L; i++) {
        if (scanf("%d", &w[i]) != 1 || w[i] < 0 || w[i] >= V) goto invalid_input;
    }
    double tmax;
    if (scanf("%d %lf", &W, &tmax) != 2 || W < 1 || W > 64 || !isfinite(tmax) || tmax < 0) goto invalid_input;
    for (int s = 0; s < V; s++) {               /* BFS all pairs */
        for (int t = 0; t < V; t++) dist[s][t] = 30000;
        int q[MAXV], h = 0, tl = 0; q[tl++] = s; dist[s][s] = 0;
        while (h < tl) { int v = q[h++]; for (int k = 0; k < deg[v]; k++) { int u = adj[v][k]; if (dist[s][u] == 30000) { dist[s][u] = dist[s][v] + 1; q[tl++] = u; } } }
    }
    double t0 = now();
    curcost = cost_seq(w, L);
    int improved = 1, passes = 0; long long applied = 0;
    while (improved && now() - t0 < tmax) {
        improved = 0; passes++;
        for (int s = 0; s < L && now() - t0 < tmax; s++) {
            if (L <= W + 2) break;
            endA = w[s]; endB = w[(s + W + 1) % L];
            nouter = 0;
            for (int i = 0; i < L - W; i++) outer[nouter++] = w[(s + W + 1 + i) % L];   /* endB ... endA */
            bestcost = curcost; bestlen = -1;
            for (int k = W; k >= W - 2 && k >= 0; k -= 2) dfs(0, k, endA);
            if (bestlen >= 0 && bestcost < curcost - 1e-9) {
                int n = 0;
                for (int i = 0; i < nouter; i++) tmp[n++] = outer[i];
                for (int i = 0; i < bestlen; i++) tmp[n++] = bestc[i];
                L = n; memcpy(w, tmp, sizeof(int) * L);
                curcost = bestcost; improved = 1; applied++;
            }
        }
    }
    fprintf(stderr, "passes %d applied %lld seconds %.2f\n", passes, applied, now() - t0);
    printf("%.9f %d\n", curcost, L);
    for (int i = 0; i < L; i++) printf("%d ", w[i]);
    printf("\n");
    return 0;
invalid_input:
    fprintf(stderr, "Invalid EWR input (vertices 1..%d, degree 0..4, walk length 1..%d, window 1..64).\n", MAXV, MAXL);
    return 1;
}
