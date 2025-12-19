#include <bits/stdc++.h>
#include <omp.h>

using namespace std;

struct MinMax
{
    double mn;
    double mx;
};

MinMax seq_minmax(const vector<double> &a)
{
    MinMax r{numeric_limits<double>::infinity(), -numeric_limits<double>::infinity()};
    for (double v : a)
    {
        r.mn = min(r.mn, v);
        r.mx = max(r.mx, v);
    }
    return r;
}

MinMax omp_minmax_reduction(const vector<double> &a, int threads)
{
    double gmin = numeric_limits<double>::infinity();
    double gmax = -numeric_limits<double>::infinity();
    omp_set_num_threads(threads);

    double t0 = omp_get_wtime();

#pragma omp parallel for reduction(min : gmin) reduction(max : gmax) schedule(static)
    for (int i = 0; i < (int)a.size(); ++i)
    {
        double v = a[i];
        if (v < gmin)
            gmin = v;
        if (v > gmax)
            gmax = v;
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[reduction] time=%.6f s\n", t1 - t0);
    return {gmin, gmax};
}

MinMax omp_minmax_manual(const vector<double> &a, int threads)
{
    double gmin = numeric_limits<double>::infinity();
    double gmax = -numeric_limits<double>::infinity();
    omp_set_num_threads(threads);

    double t0 = omp_get_wtime();

#pragma omp parallel
    {
        double lmin = numeric_limits<double>::infinity();
        double lmax = -numeric_limits<double>::infinity();

#pragma omp for schedule(static)
        for (int i = 0; i < (int)a.size(); ++i)
        {
            double v = a[i];
            if (v < lmin)
                lmin = v;
            if (v > lmax)
                lmax = v;
        }
#pragma omp critical
        {
            if (lmin < gmin)
                gmin = lmin;
            if (lmax > gmax)
                gmax = lmax;
        }
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[manual]    time=%.6f s\n", t1 - t0);
    return {gmin, gmax};
}

vector<double> make_data(size_t n, uint64_t seed = 42)
{
    vector<double> a(n);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1e6, 1e6);
    for (auto &x : a)
        x = dist(rng);
    return a;
}

struct Args
{
    bool bench = false;
    size_t n = 5'000'000;
    int threads = max(1, omp_get_max_threads());
    string method = "reduction";
};

Args parse(int argc, char **argv)
{
    Args args;
    for (int i = 1; i < argc; i++)
    {
        string s = argv[i];
        auto need = [&](const char *flag)
        { return s == flag && i + 1 < argc; };
        if (s == "--bench")
            args.bench = true;
        else if (need("--n"))
            args.n = stoull(argv[++i]);
        else if (need("--threads"))
            args.threads = stoi(argv[++i]);
        else if (need("--method"))
            args.method = argv[++i];
    }
    return args;
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);

    if (!args.bench)
    {
        auto a = make_data(args.n, 42);
        double t0 = omp_get_wtime();
        auto ref = seq_minmax(a);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;
        fprintf(stderr, "[seq]       time=%.6f s\n", t_seq);

        MinMax r{0, 0};
        if (args.method == "reduction")
            r = omp_minmax_reduction(a, args.threads);
        else if (args.method == "manual")
            r = omp_minmax_manual(a, args.threads);
        else
            r = ref;

        if (fabs(r.mn - ref.mn) > 1e-9 || fabs(r.mx - ref.mx) > 1e-9)
        {
            cerr << "Result mismatch. Got mn=" << r.mn << ", mx=" << r.mx
                 << " expected mn=" << ref.mn << ", mx=" << ref.mx << "\n";
            return 2;
        }
        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "n=" << args.n << ", threads=" << args.threads << ", method=" << args.method
             << ", min=" << r.mn << ", max=" << r.mx << "\n";
        return 0;
    }

    int hw = omp_get_max_threads();
    vector<int> thread_list;
    auto add = [&](int t)
    { if (t>0 && (thread_list.empty() || thread_list.back()!=t)) thread_list.push_back(t); };
    vector<int> raw = {1, 2, 4, 8, hw, hw + 1, 2 * hw};
    sort(raw.begin(), raw.end());
    raw.erase(unique(raw.begin(), raw.end()), raw.end());
    for (int t : raw)
        add(t);

    vector<size_t> sizes = {100'000, 1'000'000, 5'000'000, 20'000'000};

    cout << "method,n,threads,time_sec,speedup_vs_seq\n";

    for (size_t n : sizes)
    {
        auto a = make_data(n, 123);
        double t0 = omp_get_wtime();
        auto ref = seq_minmax(a);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;

        (void)ref;

        for (string method : {"reduction", "manual"})
        {
            for (int th : thread_list)
            {
                if (method == "reduction")
                {
                    omp_minmax_reduction(a, th);
                }
                else
                {
                    omp_minmax_manual(a, th);
                }

                int R = 3;
                double t_sum = 0.0;
                for (int r = 0; r < R; r++)
                {
                    double t2 = omp_get_wtime();
                    MinMax ans = (method == "reduction") ? omp_minmax_reduction(a, th)
                                                         : omp_minmax_manual(a, th);
                    double t3 = omp_get_wtime();
                    if (fabs(ans.mn - ref.mn) > 1e-9 || fabs(ans.mx - ref.mx) > 1e-9)
                    {
                        cerr << "Mismatch at n=" << n << ", threads=" << th << ", method=" << method << "\n";
                        return 3;
                    }
                    t_sum += (t3 - t2);
                }
                double t_avg = t_sum / R;
                double speedup = t_seq / t_avg;
                cout.setf(std::ios::fixed);
                cout << setprecision(6);
                cout << method << "," << n << "," << th << "," << t_avg << "," << speedup << "\n";
            }
        }
    }
    return 0;
}
