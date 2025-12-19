#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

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

double heavy_loop_seq(long long N)
{
    double acc = 0.0;

    long long heavy_start = N - N / 8;

    for (long long i = 0; i < N; ++i)
    {
        int reps;
        if (i >= heavy_start)
        {

            reps = 2000;
        }
        else
        {
            reps = 50 + static_cast<int>(i % 50);
        }

        double x = 0.0;
        for (int k = 0; k < reps; ++k)
        {
            x = x * 1.0000001 + 1.0;
        }
        acc += x;
    }
    return acc;
}

double heavy_loop_omp(long long N, int threads, SchedType sched, int chunk)
{
    double acc = 0.0;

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

    long long heavy_start = N - N / 5;

    double t0 = omp_get_wtime();

#pragma omp parallel for schedule(runtime) reduction(+ : acc)
    for (long long i = 0; i < N; ++i)
    {
        int reps;
        if (i >= heavy_start)
        {
            reps = 2000;
        }
        else
        {
            reps = 50 + static_cast<int>(i % 50);
        }

        double x = 0.0;
        for (int k = 0; k < reps; ++k)
        {
            x = x * 1.0000001 + 1.0;
        }
        acc += x;
    }

    double t1 = omp_get_wtime();
    fprintf(stderr, "[omp %s] threads=%d time=%.6f s\n",
            sched_name(sched).c_str(), threads, t1 - t0);

    return acc;
}

struct Args
{
    bool bench = false;
    long long N = 10'000'00;
    int threads = max(1, omp_get_max_threads());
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
        {
            return s == flag && i + 1 < argc;
        };
        if (s == string("--bench"))
        {
            args.bench = true;
        }
        else if (need("--N"))
        {
            args.N = stoll(argv[++i]);
        }
        else if (need("--threads"))
        {
            args.threads = stoi(argv[++i]);
        }
        else if (need("--schedule"))
        {
            args.schedule = argv[++i];
        }
        else if (need("--chunk"))
        {
            args.chunk = stoi(argv[++i]);
        }
    }
    return args;
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);
    SchedType st = parse_sched(args.schedule);

    if (!args.bench)
    {

        double t0 = omp_get_wtime();
        double ref = heavy_loop_seq(args.N);
        double t1 = omp_get_wtime();
        double t_seq = t1 - t0;
        fprintf(stderr, "[seq]   time=%.6f s\n", t_seq);

        double t2 = omp_get_wtime();
        double res = heavy_loop_omp(args.N, args.threads, st, args.chunk);
        double t3 = omp_get_wtime();
        double t_par = t3 - t2;

        fprintf(stderr, "[par]   time=%.6f s\n", t_par);
        fprintf(stderr, "[info]  seq_result=%.6e, par_result=%.6e\n", ref, res);
        fprintf(stderr, "[info]  speedup=%.3f\n", t_seq / t_par);

        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "N=" << args.N
             << ", threads=" << args.threads
             << ", schedule=" << sched_name(st)
             << ", seq_time=" << t_seq
             << ", par_time=" << t_par
             << ", speedup=" << (t_seq / t_par)
             << "\n";
        return 0;
    }

    cout << "schedule,threads,N,chunk,time_sec,speedup_vs_seq\n";

    long long N = args.N;

    int R_seq = 3;
    double t_seq_sum = 0.0;
    for (int r = 0; r < R_seq; ++r)
    {
        double t0 = omp_get_wtime();
        volatile double ref = heavy_loop_seq(N);
        double t1 = omp_get_wtime();
        (void)ref;
        t_seq_sum += (t1 - t0);
    }
    double t_seq = t_seq_sum / R_seq;

    int hw = omp_get_max_threads();
    vector<int> thread_list = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(thread_list.begin(), thread_list.end());
    thread_list.erase(unique(thread_list.begin(), thread_list.end()),
                      thread_list.end());

    vector<SchedType> scheds = {
        SchedType::STATIC,
        SchedType::DYNAMIC,
        SchedType::GUIDED};

    for (auto sched : scheds)
    {
        for (int th : thread_list)
        {
            heavy_loop_omp(N, th, sched, args.chunk);

            int R = 3;
            double tsum = 0.0;
            for (int r = 0; r < R; ++r)
            {
                double s = omp_get_wtime();
                volatile double res = heavy_loop_omp(N, th, sched, args.chunk);
                double e = omp_get_wtime();
                (void)res;
                tsum += (e - s);
            }
            double t_avg = tsum / R;
            double speedup = t_seq / t_avg;

            cout.setf(std::ios::fixed);
            cout << setprecision(6);
            cout << sched_name(sched) << ","
                 << th << ","
                 << N << ","
                 << args.chunk << ","
                 << t_avg << ","
                 << speedup << "\n";
        }
    }

    return 0;
}
