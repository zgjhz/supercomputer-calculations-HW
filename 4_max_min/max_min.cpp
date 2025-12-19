#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

double seq_row_minmax(const vector<double> &a, int nrows, int ncols)
{
    double global_max = -numeric_limits<double>::infinity();

    for (int i = 0; i < nrows; ++i)
    {
        double row_min = numeric_limits<double>::infinity();
        for (int j = 0; j < ncols; ++j)
        {
            double v = a[i * ncols + j];
            if (v < row_min)
                row_min = v;
        }
        if (row_min > global_max)
            global_max = row_min;
    }

    return global_max;
}

double omp_row_minmax_reduction(const vector<double> &a,
                                int nrows, int ncols, int threads)
{
    double global_max = -numeric_limits<double>::infinity();
    omp_set_num_threads(threads);

    double t0 = omp_get_wtime();

#pragma omp parallel for reduction(max : global_max) schedule(static)
    for (int i = 0; i < nrows; ++i)
    {
        double row_min = numeric_limits<double>::infinity();
        for (int j = 0; j < ncols; ++j)
        {
            double v = a[i * ncols + j];
            if (v < row_min)
                row_min = v;
        }
        if (row_min > global_max)
            global_max = row_min;
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[reduction] time=%.6f s\n", t1 - t0);

    return global_max;
}

vector<double> make_matrix(int nrows, int ncols, uint64_t seed = 42)
{
    vector<double> a(static_cast<size_t>(nrows) * ncols);
    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-1e6, 1e6);

    for (auto &x : a)
        x = dist(rng);

    return a;
}

struct Args
{
    bool bench = false;
    int nrows = 2000;
    int ncols = 2000;
    int threads = max(1, omp_get_max_threads());
};

Args parse(int argc, char **argv)
{
    Args args;
    for (int i = 1; i < argc; ++i)
    {
        string s = argv[i];
        auto need = [&](const char *flag)
        { return s == flag && i + 1 < argc; };

        if (s == string("--bench"))
            args.bench = true;
        else if (need("--nrows"))
            args.nrows = stoi(argv[++i]);
        else if (need("--ncols"))
            args.ncols = stoi(argv[++i]);
        else if (need("--threads"))
            args.threads = stoi(argv[++i]);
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
        auto a = make_matrix(args.nrows, args.ncols, 42);

        double t0 = omp_get_wtime();
        double ref = seq_row_minmax(a, args.nrows, args.ncols);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;
        fprintf(stderr, "[seq]       time=%.6f s\n", t_seq);

        double res = omp_row_minmax_reduction(a, args.nrows, args.ncols, args.threads);

        if (fabs(ref - res) > 1e-9)
        {
            cerr << "Mismatch! ref=" << ref << " res=" << res << "\n";
            return 2;
        }

        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "nrows=" << args.nrows
             << ", ncols=" << args.ncols
             << ", threads=" << args.threads
             << ", y=" << res << "\n";
        return 0;
    }

    cout << "nrows,ncols,threads,time_sec,speedup_vs_seq\n";

    int hw = omp_get_max_threads();
    vector<int> thread_list = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(thread_list.begin(), thread_list.end());
    thread_list.erase(unique(thread_list.begin(), thread_list.end()), thread_list.end());

    vector<int> sizes = {1000, 10000, 15000, 20000};

    for (int n : sizes)
    {
        int nrows = n;
        int ncols = n;
        auto a = make_matrix(nrows, ncols, 123);

        int R_seq = 3;
        double t_seq_sum = 0.0;
        double ref = 0.0;

        for (int r = 0; r < R_seq; ++r)
        {
            double t0 = omp_get_wtime();
            double cur = seq_row_minmax(a, nrows, ncols);
            double t1 = omp_get_wtime();

            if (r == 0)
                ref = cur;
            else if (fabs(ref - cur) > 1e-9)
            {
                cerr << "Seq mismatch at n=" << n << "\n";
                return 10;
            }
            t_seq_sum += (t1 - t0);
        }
        double t_seq = t_seq_sum / R_seq;

        for (int th : thread_list)
        {
            omp_row_minmax_reduction(a, nrows, ncols, th);

            int R = 3;
            double tsum = 0.0;
            for (int r = 0; r < R; ++r)
            {
                double s = omp_get_wtime();
                double res = omp_row_minmax_reduction(a, nrows, ncols, th);
                double e = omp_get_wtime();

                if (fabs(ref - res) > 1e-9)
                {
                    cerr << "Mismatch at n=" << n << ", threads=" << th << "\n";
                    return 3;
                }

                tsum += (e - s);
            }

            double t_avg = tsum / R;
            double speedup = t_seq / t_avg;

            cout.setf(std::ios::fixed);
            cout << setprecision(6);
            cout << nrows << "," << ncols << "," << th << "," << t_avg << "," << speedup << "\n";
        }
    }

    return 0;
}
