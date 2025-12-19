#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

static inline double INF_POS() { return numeric_limits<double>::infinity(); }
static inline double INF_NEG() { return -numeric_limits<double>::infinity(); }

vector<double> make_matrix(int nrows, int ncols, uint64_t seed = 42)
{
    vector<double> a((size_t)nrows * ncols);
    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-1e6, 1e6);
    for (auto &x : a)
        x = dist(rng);
    return a;
}

double seq_rowminmax(const vector<double> &a, int nrows, int ncols)
{
    double global_max = INF_NEG();
    for (int i = 0; i < nrows; ++i)
    {
        double row_min = INF_POS();
        const double *row = &a[(size_t)i * ncols];
        for (int j = 0; j < ncols; ++j)
            row_min = min(row_min, row[j]);
        global_max = max(global_max, row_min);
    }
    return global_max;
}

double omp_rowminmax_outer_only(const vector<double> &a, int nrows, int ncols,
                                int outer_threads, omp_sched_t sched, int chunk)
{
    omp_set_dynamic(0);
    omp_set_num_threads(outer_threads);
    omp_set_schedule(sched, chunk);

    double global_max = INF_NEG();

#pragma omp parallel for schedule(runtime) reduction(max : global_max)
    for (int i = 0; i < nrows; ++i)
    {
        double row_min = INF_POS();
        const double *row = &a[(size_t)i * ncols];
        for (int j = 0; j < ncols; ++j)
            row_min = min(row_min, row[j]);
        global_max = max(global_max, row_min);
    }
    return global_max;
}

double omp_rowminmax_nested(const vector<double> &a, int nrows, int ncols,
                            int outer_threads, int inner_threads,
                            omp_sched_t outer_sched, int outer_chunk,
                            omp_sched_t inner_sched, int inner_chunk)
{
    omp_set_dynamic(0);

    omp_set_max_active_levels(2);
    omp_set_nested(1);

    double global_max = INF_NEG();

    omp_set_schedule(outer_sched, outer_chunk);

#pragma omp parallel num_threads(outer_threads) reduction(max : global_max)
    {
#pragma omp for schedule(runtime)
        for (int i = 0; i < nrows; ++i)
        {
            const double *row = &a[(size_t)i * ncols];

            double row_min = INF_POS();

            omp_set_schedule(inner_sched, inner_chunk);

#pragma omp parallel for num_threads(inner_threads) schedule(runtime) reduction(min : row_min)
            for (int j = 0; j < ncols; ++j)
            {
                row_min = min(row_min, row[j]);
            }

            global_max = max(global_max, row_min);
        }
    }

    return global_max;
}

static omp_sched_t parse_sched(const string &s)
{
    if (s == "static")
        return omp_sched_static;
    if (s == "dynamic")
        return omp_sched_dynamic;
    if (s == "guided")
        return omp_sched_guided;
    // по умолчанию
    return omp_sched_static;
}

static const char *sched_name(omp_sched_t t)
{
    switch (t)
    {
    case omp_sched_static:
        return "static";
    case omp_sched_dynamic:
        return "dynamic";
    case omp_sched_guided:
        return "guided";
    default:
        return "unknown";
    }
}

struct Args
{
    bool bench = false;
    int nrows = 2000;
    int ncols = 2000;

    int threads = 4;
    string sched = "static";
    int chunk = 1;

    int outer_threads = 2;
    int inner_threads = 2;
    string outer_sched = "static";
    int outer_chunk = 1;
    string inner_sched = "static";
    int inner_chunk = 64;

    string mode = "outer";
};

static Args parse(int argc, char **argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        string s = argv[i];
        auto need = [&](const char *flag)
        { return s == flag && i + 1 < argc; };

        if (s == "--bench")
            a.bench = true;
        else if (need("--nrows"))
            a.nrows = stoi(argv[++i]);
        else if (need("--ncols"))
            a.ncols = stoi(argv[++i]);

        else if (need("--mode"))
            a.mode = argv[++i];

        else if (need("--threads"))
            a.threads = stoi(argv[++i]);
        else if (need("--sched"))
            a.sched = argv[++i];
        else if (need("--chunk"))
            a.chunk = stoi(argv[++i]);

        else if (need("--outer_threads"))
            a.outer_threads = stoi(argv[++i]);
        else if (need("--inner_threads"))
            a.inner_threads = stoi(argv[++i]);
        else if (need("--outer_sched"))
            a.outer_sched = argv[++i];
        else if (need("--outer_chunk"))
            a.outer_chunk = stoi(argv[++i]);
        else if (need("--inner_sched"))
            a.inner_sched = argv[++i];
        else if (need("--inner_chunk"))
            a.inner_chunk = stoi(argv[++i]);
    }
    return a;
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);

    auto A = make_matrix(args.nrows, args.ncols, 123);

    double t0 = omp_get_wtime();
    double ref = seq_rowminmax(A, args.nrows, args.ncols);
    double t1 = omp_get_wtime();
    double t_seq = t1 - t0;

    if (!args.bench)
    {
        double res = 0.0, tp = 0.0;
        if (args.mode == "outer")
        {
            omp_sched_t sch = parse_sched(args.sched);
            double s0 = omp_get_wtime();
            res = omp_rowminmax_outer_only(A, args.nrows, args.ncols, args.threads, sch, args.chunk);
            double s1 = omp_get_wtime();
            tp = s1 - s0;
        }
        else
        {
            omp_sched_t os = parse_sched(args.outer_sched);
            omp_sched_t is = parse_sched(args.inner_sched);
            double s0 = omp_get_wtime();
            res = omp_rowminmax_nested(A, args.nrows, args.ncols,
                                       args.outer_threads, args.inner_threads,
                                       os, args.outer_chunk,
                                       is, args.inner_chunk);
            double s1 = omp_get_wtime();
            tp = s1 - s0;
        }

        if (fabs(res - ref) > 1e-9)
        {
            cerr << "Mismatch! ref=" << ref << " res=" << res << "\n";
            return 2;
        }

        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "nrows=" << args.nrows << " ncols=" << args.ncols
             << " seq_time=" << t_seq
             << " par_time=" << tp
             << " speedup=" << (t_seq / tp)
             << " mode=" << args.mode
             << "\n";
        return 0;
    }

    cout << "mode,nrows,ncols,outer_threads,inner_threads,outer_sched,outer_chunk,inner_sched,inner_chunk,time_sec,speedup_vs_seq\n";

    int hw = omp_get_max_threads();
    vector<int> nlist = {500, 1000, 2000, 4000};
    vector<string> scheds = {"static", "dynamic", "guided"};

    vector<int> totals = {1, 2, 4, min(8, hw), hw};

    int R = 3;

    for (int n : nlist)
    {
        int nrows = n, ncols = n;
        auto M = make_matrix(nrows, ncols, 777);

        double tseq_sum = 0.0;
        for (int r = 0; r < R; ++r)
        {
            double s0 = omp_get_wtime();
            volatile double tmp = seq_rowminmax(M, nrows, ncols);
            double s1 = omp_get_wtime();
            (void)tmp;
            tseq_sum += (s1 - s0);
        }
        double t_seq_loc = tseq_sum / R;

        for (int total : totals)
        {
            for (auto sc : scheds)
            {
                omp_sched_t sch = parse_sched(sc);

                (void)omp_rowminmax_outer_only(M, nrows, ncols, total, sch, 1);

                double tsum = 0.0;
                for (int r = 0; r < R; ++r)
                {
                    double s0 = omp_get_wtime();
                    double res = omp_rowminmax_outer_only(M, nrows, ncols, total, sch, 1);
                    double s1 = omp_get_wtime();
                    if (fabs(res - ref) > 1e9)
                    {
                    }
                    tsum += (s1 - s0);
                }
                double tavg = tsum / R;
                cout << "outer" << "," << nrows << "," << ncols << ","
                     << total << "," << 1 << ","
                     << sc << "," << 1 << ","
                     << "none" << "," << 0 << ","
                     << fixed << setprecision(6) << tavg << ","
                     << (t_seq_loc / tavg) << "\n";
            }
        }

        for (int total : totals)
        {
            vector<pair<int, int>> splits;
            for (int o = 1; o <= total; ++o)
            {
                if (total % o == 0)
                    splits.push_back({o, total / o});
            }
            vector<pair<int, int>> pick;
            if (!splits.empty())
            {
                pick.push_back({1, total});
                int best = 0;
                double bestd = 1e18;
                for (int i = 0; i < (int)splits.size(); ++i)
                {
                    double d = fabs(sqrt((double)total) - splits[i].first);
                    if (d < bestd)
                    {
                        bestd = d;
                        best = i;
                    }
                }
                pick.push_back(splits[best]);
                pick.push_back({total, 1});
                sort(pick.begin(), pick.end());
                pick.erase(unique(pick.begin(), pick.end()), pick.end());
            }

            for (auto [o, inr] : pick)
            {
                for (auto osc : scheds)
                    for (auto isc : scheds)
                    {
                        omp_sched_t os = parse_sched(osc);
                        omp_sched_t is = parse_sched(isc);

                        (void)omp_rowminmax_nested(M, nrows, ncols, o, inr, os, 1, is, 256);

                        double tsum = 0.0;
                        for (int r = 0; r < R; ++r)
                        {
                            double s0 = omp_get_wtime();
                            double res = omp_rowminmax_nested(M, nrows, ncols, o, inr, os, 1, is, 256);
                            double s1 = omp_get_wtime();
                            (void)res;
                            tsum += (s1 - s0);
                        }
                        double tavg = tsum / R;

                        cout << "nested" << "," << nrows << "," << ncols << ","
                             << o << "," << inr << ","
                             << osc << "," << 1 << ","
                             << isc << "," << 64 << ","
                             << fixed << setprecision(6) << tavg << ","
                             << (t_seq_loc / tavg) << "\n";
                    }
            }
        }
    }

    return 0;
}
