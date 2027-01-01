// Generate the suit-averaged preflop showdown equity matrix in the chart directory.
// C++17. No betting, rake or hidden-information inputs. Ranks 2..14; suit 0..3.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace std;
using Cards = array<int, 2>;
constexpr int N = 169, SAMPLES = 20000;
const string ranks = "AKQJT98765432";
string names[N];
vector<Cards> hands[N];
double equity[N][N];

int straight(unsigned mask) {
    if (mask & (1u << 14)) mask |= 2u;
    unsigned runs = mask & (mask >> 1) & (mask >> 2) & (mask >> 3) & (mask >> 4);
    return runs ? 35 - __builtin_clz(runs) : 0;
}

int highest(unsigned mask, int count) {
    int value = 0;
    while (count--) {
        int rank = 31 - __builtin_clz(mask);
        value = 16 * value + rank;
        mask ^= 1u << rank;
    }
    return value;
}

int rank7(Cards hole, const int *board) {
    unsigned singles = 0, pairs = 0, trips = 0, quads = 0, suits[4] = {};
    for (int i = 0; i < 7; ++i) {
        int c = i < 2 ? hole[i] : board[i-2];
        unsigned bit = 1u << (c / 4 + 2);
        quads |= trips & bit;
        trips |= pairs & bit;
        pairs |= singles & bit;
        singles |= bit;
        suits[c % 4] |= bit;
    }
    constexpr int unit = 1 << 20;
    unsigned flush = 0;
    for (unsigned mask : suits)
        if (__builtin_popcount(mask) >= 5) flush = mask;
    if (flush && straight(flush)) return 8 * unit + straight(flush);
    if (quads) return 7 * unit + highest(quads, 1) * 16 + highest(singles ^ quads, 1);
    if (trips) {
        int t = highest(trips, 1);
        unsigned rest = pairs ^ (1u << t);
        if (rest) return 6 * unit + t * 16 + highest(rest, 1);
    }
    if (flush) return 5 * unit + highest(flush, 5);
    if (int high = straight(singles)) return 4 * unit + high;
    if (trips) return 3 * unit + highest(trips, 1) * 256 + highest(singles ^ trips, 2);
    if (pairs & (pairs-1)) {
        int a = highest(pairs, 1), b = highest(pairs ^ (1u << a), 1);
        return 2 * unit + a * 256 + b * 16 + highest(singles ^ (1u << a) ^ (1u << b), 1);
    }
    if (pairs) return unit + highest(pairs, 1) * 4096 + highest(singles ^ pairs, 3);
    return highest(singles, 5);
}

void run(int worker, int threads) {
    for (int i = worker; i < N; i += threads) {
        equity[i][i] = 0.5;
        for (int j = i+1; j < N; ++j) {
            mt19937 rng(19381 + i * N + j);
            Cards a = hands[i][0];
            vector<Cards> allowed;
            for (auto b : hands[j])
                if (a[0]!=b[0] && a[0]!=b[1] && a[1]!=b[0] && a[1]!=b[1])
                    allowed.push_back(b);
            int score = 0;
            uniform_int_distribution<int> select(0, int(allowed.size()) - 1), card(0, 51);
            for (int k=0; k<SAMPLES; ++k) {
                Cards b = allowed[select(rng)];
                uint64_t used = (1ULL<<a[0]) | (1ULL<<a[1]) | (1ULL<<b[0]) | (1ULL<<b[1]);
                int board[5];
                for (int &c : board) {
                    do { c = card(rng); } while (used & (1ULL<<c));
                    used |= 1ULL<<c;
                }
                int x = rank7(a, board), y = rank7(b, board);
                score += (x>y)*2 + (x==y);
            }
            equity[i][j] = score / (2.0 * SAMPLES);
            equity[j][i] = 1 - equity[i][j];
        }
    }
}

int main(int argc, char **argv) {
    if (argc==2 && string(argv[1])=="--compare") {
        int cards[7];
        while (cin >> cards[0]) {
            for (int i=1; i<7; ++i) if (!(cin >> cards[i])) return 1;
            cout << rank7({cards[0],cards[1]}, cards+2) << '\n';
        }
        return 0;
    }
    for (int i=0;i<N;++i) {
        int r=i/13, c=i%13;
        names[i]=string(1,ranks[min(r,c)]) + ranks[max(r,c)] + (r<c?"s":r>c?"o":"");
        for (int s=0;s<4;++s) for (int t=0;t<4;++t) {
            if (r==c ? s>=t : ((r<c)!=(s==t))) continue;
            hands[i].push_back({4*(12-min(r,c))+s,4*(12-max(r,c))+t});
        }
    }
    vector<thread> jobs;
    for (int i=0;i<6;++i) jobs.emplace_back(run,i,6);
    for (auto &j : jobs) j.join();
    cout << "hand";
    for (auto &n : names) cout << "," << n;
    cout << '\n';
    for (int i=0; i<N; ++i) {
        cout << names[i];
        for (double value : equity[i]) cout << "," << value;
        cout << '\n';
    }
}
