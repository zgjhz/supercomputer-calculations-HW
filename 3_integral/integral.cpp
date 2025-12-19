#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

struct Func
{
    string name;
    function<double(double)> f;
    function<double(double, double)> exact;
};

Func make_func(const string &id)
{
    if (id == "sin")
    {
        return {"sin",
                [](double x)
                { return sin(x); },
                [](double a, double b)
                { return cos(a) - cos(b); }};
    }
    if (id == "exp")
    {
        return {"exp",
                [](double x)
                { return exp(x); },
                [](double a, double b)
                { return exp(b) - exp(a); }};
    }
    if (id == "x2")
    {
        return {"x2",
                [](double x)
                { return x * x; },
                [](double a, double b)
                { return (b * b * b - a * a * a) / 3.0; }};
    }
    return make_func("sin");
}

enum class Rule
{
    LEFT,
    MID,
    RIGHT
};
string rule_name(Rule r) { return r == Rule::LEFT ? "left" : r == Rule::MID ? "mid"
                                                                            : "right"; }

inline double point_for(long long i, double a, double h, Rule rule)
{
    switch (rule)
    {
    case Rule::LEFT:
        return a + i * h;
    case Rule::MID:
        return a + (i + 0.5) * h;
    case Rule::RIGHT:
        return a + (i + 1) * h;
    }
    return a;
}

double seq_integral(const Func &F, double a, double b, long long N, Rule rule)
{
    double h = (b - a) / double(N);
    double sum = 0.0;
    for (long long i = 0; i < N; ++i)
        sum += F.f(point_for(i, a, h, rule));
    return sum * h;
}

double omp_integral_reduction(const Func &F, double a, double b, long long N,
                              int threads, Rule rule)
{
    double h = (b - a) / double(N);
    double sum = 0.0;

    omp_set_num_threads(threads);
    double t0 = omp_get_wtime();

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (long long i = 0; i < N; ++i)
        sum += F.f(point_for(i, a, h, rule));

    double t1 = omp_get_wtime();
    fprintf(stderr, "[reduction] time=%.6f s\n", t1 - t0);

    return sum * h;
}

struct Args
{
    bool bench = false;
    double a = 0.0, b = M_PI;
    long long N = 5'000'000;
    int threads = max(1, omp_get_max_threads());
    string method = "reduction";
    string func = "sin";
    string rule = "mid";
};

Args parse(int argc, char **argv)
{
    Args args;
    for (int i = 1; i < argc; ++i)
    {
        string s = argv[i];
        auto need = [&](string f)
        { return s == f && i + 1 < argc; };
        if (s == "--bench")
            args.bench = true;
        else if (need("--a"))
            args.a = stod(argv[++i]);
        else if (need("--b"))
            args.b = stod(argv[++i]);
        else if (need("--N"))
            args.N = stoll(argv[++i]);
        else if (need("--threads"))
            args.threads = stoi(argv[++i]);
        else if (need("--method"))
            args.method = argv[++i];
        else if (need("--func"))
            args.func = argv[++i];
        else if (need("--rule"))
            args.rule = argv[++i];
    }
    return args;
}

Rule parse_rule(const string &r)
{
    if (r == "left")
        return Rule::LEFT;
    if (r == "right")
        return Rule::RIGHT;
    return Rule::MID;
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);
    Func F = make_func(args.func);
    Rule R = parse_rule(args.rule);

    if (!args.bench)
    {
        auto ref = seq_integral(F, args.a, args.b, args.N, R);
        auto res = omp_integral_reduction(F, args.a, args.b, args.N,
                                          args.threads, R);

        cout.setf(std::ios::fixed);
        cout << setprecision(12);
        cout << "func=" << F.name
             << ", rule=" << rule_name(R)
             << ", a=" << args.a << ", b=" << args.b
             << ", N=" << args.N
             << ", threads=" << args.threads
             << ", integral=" << res;

        if (F.exact)
            cout << ", abs_err=" << fabs(res - F.exact(args.a, args.b));

        cout << "\n";
        return 0;
    }

    cout << "func,rule,N,threads,time_sec,estimate,abs_err,speedup_vs_seq\n";
    int hw = omp_get_max_threads();
    vector<int> ths = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(ths.begin(), ths.end());
    ths.erase(unique(ths.begin(), ths.end()), ths.end());

    vector<long long> Ns = {100'000, 1'000'000, 5'000'000, 20'000'000};

    for (auto N : Ns)
    {
        double T0 = omp_get_wtime();
        double seq_val = seq_integral(F, args.a, args.b, N, R);
        double T1 = omp_get_wtime();
        double Tseq = T1 - T0;

        for (int t : ths)
        {
            (void)omp_integral_reduction(F, args.a, args.b, N, t, R);

            double tsum = 0, est = 0;
            for (int r = 0; r < 3; ++r)
            {
                double s = omp_get_wtime();
                est = omp_integral_reduction(F, args.a, args.b, N, t, R);
                double e = omp_get_wtime();
                tsum += (e - s);
            }
            double Tavg = tsum / 3;
            double err = F.exact ? fabs(est - F.exact(args.a, args.b)) : -1;

            cout.setf(std::ios::fixed);
            cout << setprecision(6);
            cout << F.name << "," << rule_name(R) << ","
                 << N << "," << t << ","
                 << Tavg << ",";

            cout << setprecision(12) << est << ",";
            cout << setprecision(6) << err << ",";
            cout << setprecision(6) << (Tseq / Tavg) << "\n";
        }
    }
}
