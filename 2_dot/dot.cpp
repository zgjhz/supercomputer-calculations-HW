#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

double seq_dot(const vector<double> &a, const vector<double> &b)
{
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += a[i] * b[i];
    return sum;
}

double omp_dot_reduction(const vector<double> &a, const vector<double> &b, int threads)
{
    double sum = 0.0;
    omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (int i = 0; i < (int)a.size(); ++i)
        sum += a[i] * b[i];

    double t1 = omp_get_wtime();
    fprintf(stderr, "[reduction] time=%.6f s\n", t1 - t0);
    return sum;
}

double omp_dot_manual(const vector<double> &a, const vector<double> &b, int threads)
{
    double global_sum = 0.0;
    omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

#pragma omp parallel
    {
        double local_sum = 0.0;
#pragma omp for schedule(static)
        for (int i = 0; i < (int)a.size(); ++i)
            local_sum += a[i] * b[i];

#pragma omp critical
        global_sum += local_sum;
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[manual] time=%.6f s\n", t1 - t0);
    return global_sum;
}

vector<double> make_vec(size_t n, uint64_t seed)
{
    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-1.0, 1.0);
    vector<double> v(n);
    for (auto &x : v)
        x = dist(rng);
    return v;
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
    for (int i = 1; i < argc; ++i)
    {
        string s = argv[i];
        auto next = [&](string flag)
        { return (s == flag && i + 1 < argc); };
        if (s == "--bench")
            args.bench = true;
        else if (next("--n"))
            args.n = stoull(argv[++i]);
        else if (next("--threads"))
            args.threads = stoi(argv[++i]);
        else if (next("--method"))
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
        auto a = make_vec(args.n, 42);
        auto b = make_vec(args.n, 777);

        double t0 = omp_get_wtime();
        double ref = seq_dot(a, b);
        double t1 = omp_get_wtime();
        fprintf(stderr, "[seq] time=%.6f s\n", t1 - t0);

        double res = 0.0;
        if (args.method == "reduction")
            res = omp_dot_reduction(a, b, args.threads);
        else if (args.method == "manual")
            res = omp_dot_manual(a, b, args.threads);
        else
            res = ref;

        if (fabs(ref - res) > 1e-6)
            cerr << "Mismatch! ref=" << ref << " res=" << res << endl;
        else
            cout << "n=" << args.n << ", threads=" << args.threads << ", method=" << args.method << ", dot=" << res << endl;
        return 0;
    }

    cout << "method,n,threads,time_sec,speedup_vs_seq\n";
    int hw = omp_get_max_threads();
    vector<int> threads = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(threads.begin(), threads.end());
    threads.erase(unique(threads.begin(), threads.end()), threads.end());
    vector<size_t> sizes = {100'000, 1'000'000, 5'000'000, 20'000'000};

    for (auto n : sizes)
    {
        auto a = make_vec(n, 123);
        auto b = make_vec(n, 321);
        double t0 = omp_get_wtime();
        double ref = seq_dot(a, b);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;

        for (string method : {"reduction", "manual"})
        {
            for (int th : threads)
            {
                int R = 3;
                double tsum = 0.0;
                for (int r = 0; r < R; ++r)
                {
                    double start = omp_get_wtime();
                    double res = (method == "reduction") ? omp_dot_reduction(a, b, th)
                                                         : omp_dot_manual(a, b, th);
                    double end = omp_get_wtime();
                    if (fabs(ref - res) > 1e-6)
                        cerr << "Mismatch at n=" << n << endl;
                    tsum += (end - start);
                }
                double t_avg = tsum / R;
                cout.setf(std::ios::fixed);
                cout << setprecision(6);
                cout << method << "," << n << "," << th << "," << t_avg << "," << (t_seq / t_avg) << "\n";
            }
        }
    }
}
