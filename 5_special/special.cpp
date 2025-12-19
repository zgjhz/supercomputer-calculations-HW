#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

enum class MatrixType
{
    FULL,
    LOWER,
    UPPER,
    BAND
};

MatrixType parse_matrix_type(const string &s)
{
    if (s == "full")
        return MatrixType::FULL;
    if (s == "lower")
        return MatrixType::LOWER;
    if (s == "upper")
        return MatrixType::UPPER;
    if (s == "band")
        return MatrixType::BAND;
    return MatrixType::FULL;
}

string matrix_type_name(MatrixType t)
{
    switch (t)
    {
    case MatrixType::FULL:
        return "full";
    case MatrixType::LOWER:
        return "lower";
    case MatrixType::UPPER:
        return "upper";
    case MatrixType::BAND:
        return "band";
    }
    return "full";
}

inline void row_range(int i, int ncols, MatrixType mt, int bw, int &j0, int &j1)
{
    switch (mt)
    {
    case MatrixType::FULL:
        j0 = 0;
        j1 = ncols - 1;
        break;
    case MatrixType::LOWER:
        j0 = 0;
        j1 = min(i, ncols - 1);
        break;
    case MatrixType::UPPER:
        j0 = min(i, ncols - 1);
        j1 = ncols - 1;
        break;
    case MatrixType::BAND:
        j0 = max(0, i - bw);
        j1 = min(ncols - 1, i + bw);
        break;
    }
}

double seq_row_minmax(const vector<double> &a,
                      int nrows, int ncols,
                      MatrixType mt, int bw)
{
    double global_max = -numeric_limits<double>::infinity();

    for (int i = 0; i < nrows; ++i)
    {
        int j0, j1;
        row_range(i, ncols, mt, bw, j0, j1);
        if (j0 > j1)
            continue;

        double row_min = numeric_limits<double>::infinity();
        for (int j = j0; j <= j1; ++j)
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

enum class SchedType
{
    STATIC,
    DYNAMIC,
    GUIDED
};

SchedType parse_sched(const string &s)
{
    if (s == "static")
        return SchedType::STATIC;
    if (s == "dynamic")
        return SchedType::DYNAMIC;
    if (s == "guided")
        return SchedType::GUIDED;
    return SchedType::STATIC;
}

string sched_name(SchedType s)
{
    switch (s)
    {
    case SchedType::STATIC:
        return "static";
    case SchedType::DYNAMIC:
        return "dynamic";
    case SchedType::GUIDED:
        return "guided";
    }
    return "static";
}

double omp_row_minmax_scheduled(const vector<double> &a,
                                int nrows, int ncols,
                                MatrixType mt, int bw,
                                int threads,
                                SchedType sched,
                                int chunk)
{
    double global_max = -numeric_limits<double>::infinity();

    omp_set_num_threads(threads);

    omp_sched_t pol;
    switch (sched)
    {
    case SchedType::STATIC:
        pol = omp_sched_static;
        break;
    case SchedType::DYNAMIC:
        pol = omp_sched_dynamic;
        break;
    case SchedType::GUIDED:
        pol = omp_sched_guided;
        break;
    }
    omp_set_schedule(pol, chunk > 0 ? chunk : 0);

    double t0 = omp_get_wtime();

#pragma omp parallel for schedule(runtime) reduction(max : global_max)
    for (int i = 0; i < nrows; ++i)
    {
        int j0, j1;
        row_range(i, ncols, mt, bw, j0, j1);
        if (j0 > j1)
            continue;

        double row_min = numeric_limits<double>::infinity();
        for (int j = j0; j <= j1; ++j)
        {
            double v = a[i * ncols + j];
            if (v < row_min)
                row_min = v;
        }
        if (row_min > global_max)
            global_max = row_min;
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[omp %s] threads=%d time=%.6f s\n",
            sched_name(sched).c_str(), threads, t1 - t0);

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
    string matrix_type = "lower";
    int bandwidth = 10;
    string schedule = "static";
    int chunk = 0;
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
        else if (need("--matrix"))
            args.matrix_type = argv[++i];
        else if (need("--bw"))
            args.bandwidth = stoi(argv[++i]);
        else if (need("--schedule"))
            args.schedule = argv[++i];
        else if (need("--chunk"))
            args.chunk = stoi(argv[++i]);
    }
    return args;
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);
    MatrixType mt = parse_matrix_type(args.matrix_type);
    SchedType st = parse_sched(args.schedule);

    if (!args.bench)
    {
        auto a = make_matrix(args.nrows, args.ncols, 42);

        double t0 = omp_get_wtime();
        double ref = seq_row_minmax(a, args.nrows, args.ncols, mt, args.bandwidth);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;
        fprintf(stderr, "[seq] time=%.6f s\n", t_seq);

        double res = omp_row_minmax_scheduled(a,
                                              args.nrows, args.ncols,
                                              mt, args.bandwidth,
                                              args.threads,
                                              st,
                                              args.chunk);

        if (fabs(ref - res) > 1e-9)
        {
            cerr << "Mismatch! ref=" << ref << " res=" << res << "\n";
            return 2;
        }

        double t2 = omp_get_wtime();
        double t_par = t2 - t1;
        double speedup = t_seq / (t_par > 0 ? t_par : 1.0);

        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "matrix=" << matrix_type_name(mt)
             << ", nrows=" << args.nrows
             << ", ncols=" << args.ncols
             << ", schedule=" << sched_name(st)
             << ", threads=" << args.threads
             << ", y=" << res
             << ", seq_time=" << t_seq
             << ", par_time=" << t_par
             << ", speedup=" << speedup
             << "\n";
        return 0;
    }

    cout << "matrix_type,bandwidth,nrows,ncols,schedule,threads,time_sec,speedup_vs_seq\n";

    int hw = omp_get_max_threads();
    vector<int> thread_list = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(thread_list.begin(), thread_list.end());
    thread_list.erase(unique(thread_list.begin(), thread_list.end()), thread_list.end());

    vector<int> sizes = {1000, 10000, 15000, 20000};

    vector<SchedType> scheds = {SchedType::STATIC, SchedType::DYNAMIC, SchedType::GUIDED};

    for (int n : sizes)
    {
        int nrows = n;
        int ncols = n;
        auto a = make_matrix(nrows, ncols, 123);

        int R_seq = 3;
        double ref = 0.0;
        double t_seq_sum = 0.0;

        for (int r = 0; r < R_seq; ++r)
        {
            double t0 = omp_get_wtime();
            double cur = seq_row_minmax(a, nrows, ncols, mt, args.bandwidth);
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

        for (auto sched : scheds)
        {
            for (int th : thread_list)
            {
                omp_row_minmax_scheduled(a, nrows, ncols, mt, args.bandwidth, th, sched, args.chunk);

                int R = 3;
                double tsum = 0.0;
                for (int r = 0; r < R; ++r)
                {
                    double s = omp_get_wtime();
                    double res = omp_row_minmax_scheduled(a, nrows, ncols,
                                                          mt, args.bandwidth,
                                                          th, sched, args.chunk);
                    double e = omp_get_wtime();

                    if (fabs(ref - res) > 1e-9)
                    {
                        cerr << "Mismatch at n=" << n
                             << ", threads=" << th
                             << ", sched=" << sched_name(sched) << "\n";
                        return 3;
                    }
                    tsum += (e - s);
                }

                double t_avg = tsum / R;
                double speedup = t_seq / t_avg;

                cout.setf(std::ios::fixed);
                cout << setprecision(6);
                cout << matrix_type_name(mt) << ","
                     << args.bandwidth << ","
                     << nrows << ","
                     << ncols << ","
                     << sched_name(sched) << ","
                     << th << ","
                     << t_avg << ","
                     << speedup << "\n";
            }
        }
    }

    return 0;
}
