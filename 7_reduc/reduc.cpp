#include <bits/stdc++.h>
#include <omp.h>

using namespace std;

double seq_sum(const vector<double> &a)
{
    double s = 0.0;
    for (double v : a)
        s += v;
    return s;
}

double omp_sum_reduction(const vector<double> &a, int threads)
{
    double sum = 0.0;
    omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (int i = 0; i < (int)a.size(); ++i)
        sum += a[i];

    double t1 = omp_get_wtime();
    fprintf(stderr, "[reduction] threads=%d time=%.6f s\n",
            threads, t1 - t0);
    return sum;
}

double omp_sum_atomic(const vector<double> &a, int threads)
{
    double sum = 0.0;
    omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)a.size(); ++i)
    {
        double v = a[i];
#pragma omp atomic
        sum += v;
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[atomic]    threads=%d time=%.6f s\n",
            threads, t1 - t0);
    return sum;
}

double omp_sum_critical(const vector<double> &a, int threads)
{
    double sum = 0.0;
    omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)a.size(); ++i)
    {
        double v = a[i];
#pragma omp critical
        {
            sum += v;
        }
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[critical]  threads=%d time=%.6f s\n",
            threads, t1 - t0);
    return sum;
}

double omp_sum_lock(const vector<double> &a, int threads)
{
    double sum = 0.0;
    omp_set_num_threads(threads);

    omp_lock_t lock;
    omp_init_lock(&lock);

    double t0 = omp_get_wtime();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)a.size(); ++i)
    {
        double v = a[i];
        omp_set_lock(&lock);
        sum += v;
        omp_unset_lock(&lock);
    }

    double t1 = omp_get_wtime();
    omp_destroy_lock(&lock);

    fprintf(stderr, "[lock]      threads=%d time=%.6f s\n",
            threads, t1 - t0);
    return sum;
}

vector<double> make_vec(size_t n, uint64_t seed = 42)
{
    vector<double> a(n);
    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-1.0, 1.0);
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
    for (int i = 1; i < argc; ++i)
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

double run_method(const string &method,
                  const vector<double> &a,
                  int threads)
{
    if (method == "reduction")
        return omp_sum_reduction(a, threads);
    if (method == "atomic")
        return omp_sum_atomic(a, threads);
    if (method == "critical")
        return omp_sum_critical(a, threads);
    if (method == "lock")
        return omp_sum_lock(a, threads);

    return seq_sum(a);
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);

    if (!args.bench)
    {
        auto a = make_vec(args.n, 42);

        double t0 = omp_get_wtime();
        double ref = seq_sum(a);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;
        fprintf(stderr, "[seq]       time=%.6f s\n", t_seq);

        double res = run_method(args.method, a, args.threads);

        if (fabs(res - ref) > 1e-6)
        {
            cerr << "Mismatch! ref=" << ref << " res=" << res << "\n";
            return 2;
        }

        double t2 = omp_get_wtime();
        double t_par = t2 - t1;
        double speedup = t_seq / (t_par > 0 ? t_par : 1.0);

        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "n=" << args.n
             << ", threads=" << args.threads
             << ", method=" << args.method
             << ", sum=" << res
             << ", seq_time=" << t_seq
             << ", par_time=" << t_par
             << ", speedup=" << speedup
             << "\n";
        return 0;
    }

    cout << "method,n,threads,time_sec,speedup_vs_seq\n";

    int hw = omp_get_max_threads();
    vector<int> thread_list = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(thread_list.begin(), thread_list.end());
    thread_list.erase(unique(thread_list.begin(), thread_list.end()), thread_list.end());

    vector<size_t> sizes = {100'000, 1'000'000, 5'000'000, 20'000'000};

    vector<string> methods = {"reduction", "atomic", "critical", "lock"};

    for (size_t n : sizes)
    {
        auto a = make_vec(n, 123);

        int R_seq = 3;
        double ref = 0.0;
        double t_seq_sum = 0.0;
        for (int r = 0; r < R_seq; ++r)
        {
            double t0 = omp_get_wtime();
            double cur = seq_sum(a);
            double t1 = omp_get_wtime();
            if (r == 0)
                ref = cur;
            else if (fabs(ref - cur) > 1e-6)
            {
                cerr << "Seq mismatch at n=" << n << "\n";
                return 10;
            }
            t_seq_sum += (t1 - t0);
        }
        double t_seq = t_seq_sum / R_seq;

        for (const string &method : methods)
        {
            for (int th : thread_list)
            {

                run_method(method, a, th);

                int R = 3;
                double tsum = 0.0;
                for (int r = 0; r < R; ++r)
                {
                    double s = omp_get_wtime();
                    double res = run_method(method, a, th);
                    double e = omp_get_wtime();

                    if (fabs(res - ref) > 1e-6)
                    {
                        cerr << "Mismatch at n=" << n
                             << ", method=" << method
                             << ", threads=" << th << "\n";
                        return 3;
                    }
                    tsum += (e - s);
                }

                double t_avg = tsum / R;
                double speedup = t_seq / t_avg;

                cout.setf(std::ios::fixed);
                cout << setprecision(6);
                cout << method << ","
                     << n << ","
                     << th << ","
                     << t_avg << ","
                     << speedup << "\n";
            }
        }
    }

    return 0;
}
