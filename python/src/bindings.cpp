// The extension module ethorithm._core. ethorithm/__init__.py adds the parts that are simpler in Python.
//
// Arguments arrive as plain Python objects and are converted here, so that every error names its argument.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "ethorithm/detail/checkpoint.hpp"
#include "ethorithm/detail/kmeans.hpp"
#include "ethorithm/ethorithm.hpp"

namespace py = pybind11;
namespace et = ethorithm;

namespace {

using Clock = std::chrono::steady_clock;

// How long C++ runs before Python gets a chance to see Ctrl-C.
constexpr std::chrono::milliseconds SLICE{50};
constexpr std::size_t MAX_SLICE_NODES = 500;

// The most stops to compute a cost matrix for: 3.2 GB of doubles. Where the system hands out memory it does not have,
// a mistyped size would otherwise end the whole process instead of raising MemoryError.
constexpr std::uint64_t MAX_STOPS = 20000;

std::string type_name(py::handle value) { return py::cast<std::string>(py::type::of(value).attr("__name__")); }

// Runs pending signal handlers; Ctrl-C comes out as KeyboardInterrupt.
void check_signals() {
  if (PyErr_CheckSignals() != 0) throw py::error_already_set();
}

// ---- Interpreter lock ----

// Sleeps forever when it is destroyed while its thread is being ended; see or_park().
class Parker {
 public:
  Parker() = default;
  ~Parker() {
    // Neither a normal end nor an exception, which would count as one more.
    if (!finished && std::uncaught_exceptions() == exceptions_) {
      for (;;) std::this_thread::sleep_for(std::chrono::hours(24));
    }
  }
  Parker(const Parker&) = delete;
  Parker& operator=(const Parker&) = delete;

  bool finished = false;

 private:
  int exceptions_ = std::uncaught_exceptions();
};

// Runs a call that may ask for the interpreter lock. While Python shuts down, versions before 3.14 end any other thread
// that asks. On Linux that unwinds the C++ stack like an exception, but without the lock: it would abort at the first
// noexcept function, and release Python objects while the main thread frees them. So the unwinding stops here, and the
// thread sleeps until the process is gone, which is what Python 3.14 does itself. Elsewhere such a thread ends without
// unwinding. `call` must own nothing that needs the lock.
//
// Two limits. Other code that runs inside a call of ours, such as a finalizer the garbage collector starts, may ask for
// the lock where nothing is wrapped; a thread ended there still unwinds without it. And in a program that embeds
// Python before 3.14, a thread of the program itself that is parked here never returns, although the process goes on.
template <class Call>
auto or_park(Call call) {
  Parker parker;
  if constexpr (std::is_void_v<decltype(call())>) {
    call();
    parker.finished = true;
  } else {
    auto result = call();
    parker.finished = true;
    return result;
  }
}

// Calls Python code, or C code that may let go of the lock on the way, as NumPy does for arrays.
template <class... Args>
py::object call_python(py::handle function, const Args&... args) {
  PyObject* result = or_park([&] { return PyObject_CallFunctionObjArgs(function.ptr(), args.ptr()..., nullptr); });
  if (result == nullptr) throw py::error_already_set();
  return py::reinterpret_steal<py::object>(result);
}

// Lets other Python threads run while it exists. Unlike py::gil_scoped_release, it survives a shutdown of Python.
class Unlocked {
 public:
  Unlocked() : thread_(PyEval_SaveThread()) {}
  ~Unlocked() {
    or_park([this] { PyEval_RestoreThread(thread_); });
  }
  Unlocked(const Unlocked&) = delete;
  Unlocked& operator=(const Unlocked&) = delete;

 private:
  PyThreadState* thread_;
};

// Calls `work`, a library call with checkpoints, without the interpreter lock, but takes it back every SLICE to let
// Python see Ctrl-C. `check` is called at every checkpoint, without the lock; it may end the call by throwing.
template <class Work, class Check>
void run_unlocked(const Work& work, const Check& check) {
  std::optional<Unlocked> unlocked;
  auto last = Clock::now();
  const et::detail::AtCheckpoints at([&] {
    check();
    if (Clock::now() - last < SLICE) return;
    unlocked.reset();
    check_signals();
    unlocked.emplace();
    last = Clock::now();
  });
  unlocked.emplace();
  work();
}

template <class Work>
void run_unlocked(const Work& work) {
  run_unlocked(work, [] {});
}

// ---- Arguments ----

// Throws a new error of the given type with `cause` as its __cause__.
[[noreturn]] void raise_from(py::error_already_set& cause, PyObject* type, const std::string& message) {
  py::raise_from(cause, type, message.c_str());
  throw py::error_already_set();
}

std::string as_text(py::handle value, const std::string& what) {
  if (!py::isinstance<py::str>(value)) throw py::type_error(what + " must be a str, not " + type_name(value));
  Py_ssize_t size = 0;
  const char* text = PyUnicode_AsUTF8AndSize(value.ptr(), &size);
  if (text == nullptr) {
    py::error_already_set error;
    raise_from(error, PyExc_ValueError, what + " is not valid text");
  }
  return {text, static_cast<std::size_t>(size)};
}

std::uint64_t as_unsigned(py::handle value, const std::string& what) {
  const auto index = py::reinterpret_steal<py::object>(PyNumber_Index(value.ptr()));
  if (!index) {
    py::error_already_set error;
    if (!error.matches(PyExc_TypeError)) throw error;
    raise_from(error, PyExc_TypeError, what + " must be an integer, not " + type_name(value));
  }
  const unsigned long long number = PyLong_AsUnsignedLongLong(index.ptr());
  if (PyErr_Occurred()) {
    py::error_already_set error;
    if (!error.matches(PyExc_OverflowError)) throw error;
    raise_from(error, PyExc_ValueError, what + " must be between 0 and 2**64 - 1");
  }
  return number;
}

bool is_bool(py::handle value) {
  if (PyBool_Check(value.ptr())) return true;
  if (PyLong_Check(value.ptr())) return false;
  return py::isinstance(value, py::module_::import("numpy").attr("bool_"));
}

// A row number or a cut. A mask such as array([True, False]) must not pass for the rows 1 and 0: Python counts True as
// 1, and so do some NumPy versions for their own booleans, with a warning.
std::size_t as_index(py::handle value, const std::string& what) {
  if (is_bool(value)) throw py::type_error(what + " must be an integer, not " + type_name(value));
  // A number that is too large for std::size_t must not wrap around into an allowed one.
  constexpr std::uint64_t largest = std::numeric_limits<std::size_t>::max();
  return static_cast<std::size_t>(std::min(as_unsigned(value, what), largest));
}

// The items of anything one can iterate over. What the caller's own iterator raises comes out unchanged.
py::list as_list(py::handle value, const std::string& what) {
  const auto items = py::reinterpret_steal<py::object>(or_park([value] { return PyObject_GetIter(value.ptr()); }));
  if (!items) {
    py::error_already_set error;
    if (!error.matches(PyExc_TypeError)) throw error;
    raise_from(error, PyExc_TypeError, what + " must be a sequence or other iterable, not " + type_name(value));
  }
  return call_python(py::type::of(py::list()), items);
}

double as_double(py::handle value, const std::string& what) {
  // NumPy would parse text, drop imaginary parts and unpack arrays with one element.
  if (!PyFloat_Check(value.ptr()) && !PyLong_Check(value.ptr())) {
    const auto numpy = py::module_::import("numpy");
    if (py::isinstance(value, numpy.attr("ndarray")) || py::isinstance(value, numpy.attr("generic"))) {
      const auto kind = py::cast<std::string>(value.attr("dtype").attr("kind"));
      if (py::cast<int>(value.attr("ndim")) != 0) {
        throw py::type_error(what + " must be a number, not an array of shape " +
                             py::cast<std::string>(py::str(value.attr("shape"))));
      }
      if (std::string("biuf").find(kind) == std::string::npos) {
        throw py::type_error(what + " must be a number, not " + type_name(value));
      }
    }
  }
  const double number = or_park([value] { return PyFloat_AsDouble(value.ptr()); });
  if (number == -1.0 && PyErr_Occurred()) {
    py::error_already_set error;
    if (error.matches(PyExc_TypeError)) {
      raise_from(error, PyExc_TypeError, what + " must be a number, not " + type_name(value));
    }
    if (error.matches(PyExc_OverflowError)) raise_from(error, PyExc_ValueError, what + " is too large");
    throw error;
  }
  return number;
}

// A double as a whole number. The range is checked before the cast, which is undefined for what does not fit; up to
// 2**53, a double holds every whole number. `wants` says what the argument must be.
std::int64_t as_whole(double number, const std::string& wants) {
  if (std::trunc(number) != number) {  // also true for NaN
    throw py::value_error(wants + "; for fractions, use a smaller unit");
  }
  if (std::abs(number) > 9007199254740992.0) throw py::value_error(wants + " between -2**53 and 2**53");
  return static_cast<std::int64_t>(number);
}

// A count, for which the library names the allowed range: one below or beyond any count becomes 0 or the largest.
std::size_t as_count(py::handle value, const std::string& what) {
  const double number = as_double(value, what);
  if (std::trunc(number) != number) throw py::value_error(what + " must be a whole number");  // also for NaN
  constexpr std::uint64_t largest = std::numeric_limits<std::size_t>::max();
  const double in_range = std::clamp(number, 0.0, 9007199254740992.0);  // 2**53
  return static_cast<std::size_t>(std::min(static_cast<std::uint64_t>(in_range), largest));
}

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Any real, finite array in any memory layout, as contiguous row-major doubles.
DoubleArray as_array(py::handle value, const std::string& name) {
  const auto numpy = py::module_::import("numpy");
  // asarray() would drop the mask and keep the values under it.
  if (py::cast<bool>(call_python(numpy.attr("ma").attr("is_masked"), value))) {
    throw py::value_error(name + " must not have masked values");
  }
  py::array array;
  try {
    array = call_python(numpy.attr("asarray"), value);
  } catch (py::error_already_set& error) {
    // Rows of different lengths, for example.
    if (error.matches(PyExc_ValueError)) raise_from(error, PyExc_ValueError, name + " is not a regular array");
    if (error.matches(PyExc_TypeError)) raise_from(error, PyExc_TypeError, name + " is not an array of numbers");
    throw;
  }
  // Only integers and floats: text would be parsed and complex numbers cut.
  if (std::string("iuf").find(array.dtype().kind()) == std::string::npos) {
    throw py::type_error(name + " must hold real numbers, not " + py::cast<std::string>(py::str(array.dtype())));
  }
  auto doubles = or_park([&] { return DoubleArray::ensure(array); });
  if (!doubles) throw py::error_already_set();
  for (py::ssize_t i = 0; i < doubles.size(); ++i) {
    if (!std::isfinite(doubles.data()[i])) throw py::value_error(name + " must hold finite numbers");
  }
  return doubles;
}

std::string shape_of(const py::array& array) { return py::cast<std::string>(py::str(array.attr("shape"))); }

std::vector<double> as_vector(py::handle value, const std::string& name) {
  const DoubleArray array = as_array(value, name);
  if (array.ndim() != 1) throw py::value_error(name + " must have one dimension, not shape " + shape_of(array));
  if (array.size() == 0) throw py::value_error(name + " must not be empty");
  return {array.data(), array.data() + array.size()};
}

std::vector<et::Point2> as_points(py::handle value, const std::string& name) {
  const DoubleArray xy = as_array(value, name);
  if (xy.ndim() != 2 || xy.shape(1) != 2) {
    throw py::value_error(name + " must have shape (n, 2), not " + shape_of(xy));
  }
  std::vector<et::Point2> points;
  for (py::ssize_t i = 0; i < xy.shape(0); ++i) points.push_back({xy.at(i, 0), xy.at(i, 1)});
  return points;
}

// The C++ object inside a Python one. pybind11 alone would hand out uninitialized memory for an object whose
// __init__ never ran, such as GraphProblem.__new__(GraphProblem).
template <class T>
T& as(py::handle value, const std::string& what) {
  if (!py::isinstance<T>(value)) {
    throw py::type_error(what + " must be a " + py::cast<std::string>(py::type::of<T>().attr("__name__")) + ", not " +
                         type_name(value));
  }
  if (!py::detail::is_holder_constructed(value.ptr())) throw py::type_error(what + ": __init__() was not called");
  return py::cast<T&>(value);
}

// ---- Results: always copies ----

py::array_t<double> to_array(const std::vector<double>& data, std::vector<std::size_t> shape) {
  // NumPy's own copy would let go of the interpreter lock for a moment too short for a waiting thread to get it. In a
  // loop over population(), that keeps the thread waiting for seconds.
  py::array_t<double> out(std::move(shape));
  std::copy(data.begin(), data.end(), out.mutable_data());
  return out;
}

py::array_t<double> to_array(const std::vector<et::Point2>& points) {
  std::vector<double> xy;
  for (const et::Point2& point : points) xy.insert(xy.end(), {point.x, point.y});
  return to_array(xy, {points.size(), 2});
}

template <class T>
py::array_t<std::int64_t> to_indices(const std::vector<T>& values) {
  py::array_t<std::int64_t> out(static_cast<py::ssize_t>(values.size()));
  std::transform(values.begin(), values.end(), out.mutable_data(),
                 [](T value) { return static_cast<std::int64_t>(value); });
  return out;
}

// ---- Problems ----

void check_size(std::uint64_t stops, const std::string& name) {
  if (stops > MAX_STOPS) {
    throw py::value_error(name + ": at most " + std::to_string(MAX_STOPS) +
                          " stops, because the cost matrix holds n * n numbers");
  }
}

std::unique_ptr<et::GraphProblem> make_graph_problem(py::handle points, py::handle costs, py::handle name) {
  std::vector<et::Point2> stops = as_points(points, "points");
  std::string label = as_text(name, "name");
  if (costs.is_none()) {
    check_size(stops.size(), "points");
    return std::make_unique<et::GraphProblem>(et::GraphProblem::from_points(std::move(label), std::move(stops)));
  }

  const DoubleArray matrix = as_array(costs, "costs");
  const auto n = static_cast<py::ssize_t>(stops.size());
  if (matrix.ndim() != 2 || matrix.shape(0) != n || matrix.shape(1) != n) {
    const std::string size = std::to_string(n);
    throw py::value_error("costs must have shape (" + size + ", " + size + "), one row and column per point, not " +
                          shape_of(matrix));
  }
  const double* first = matrix.data();
  const double* last = first + matrix.size();
  if (std::any_of(first, last, [](double cost) { return cost < 0.0; })) {
    throw py::value_error("costs must not be negative");
  }
  return std::make_unique<et::GraphProblem>(std::move(label), std::move(stops), std::vector<double>(first, last));
}

py::array graph_points(py::handle self) {
  return to_array(as<et::GraphProblem>(self, "self").points());
}

py::array graph_costs(py::handle self) {
  const auto& map = as<et::GraphProblem>(self, "self");
  return to_array(map.costs(), {map.size(), map.size()});
}

et::GraphProblem random_tour(py::handle n, py::handle seed) {
  const std::uint64_t stops = as_unsigned(n, "n");
  const std::uint64_t seed_value = as_unsigned(seed, "seed");
  check_size(stops, "n");
  return et::tsp::random(static_cast<std::size_t>(stops), seed_value);
}

// The name may come from a file in another encoding than UTF-8.
py::str graph_name(py::handle self) {
  const std::string& name = as<et::GraphProblem>(self, "self").name();
  PyObject* decoded = PyUnicode_DecodeUTF8(name.data(), static_cast<Py_ssize_t>(name.size()), "replace");
  if (decoded == nullptr) throw py::error_already_set();
  return py::reinterpret_steal<py::str>(decoded);
}

et::GraphProblem read_tsplib(const py::bytes& data) {
  std::istringstream in{std::string(data)};
  return et::tsplib::read(in);
}

// Owns the Python objective. The C++ problem, and every optimizer's copy of it, only points back here, so Python's
// garbage collector sees each reference exactly once and can free an objective that refers to its own optimizer. A
// problem made in C++ has no Python code to call.
class PyContinuousProblem {
 public:
  PyContinuousProblem(py::handle lower, py::handle upper, py::object objective, py::handle name)
      : objective_(std::move(objective)),
        problem_(as_text(name, "name"), as_vector(lower, "lower"), as_vector(upper, "upper"),
                 [this](const std::vector<double>& x) { return call(x); }),
        calls_python_(true) {
    if (PyCallable_Check(objective_.ptr()) == 0) {
      throw py::type_error("objective must be callable, not " + type_name(objective_));
    }
  }
  explicit PyContinuousProblem(et::ContinuousProblem problem) : problem_(std::move(problem)), calls_python_(false) {}
  PyContinuousProblem(const PyContinuousProblem&) = delete;
  PyContinuousProblem& operator=(const PyContinuousProblem&) = delete;

  const et::ContinuousProblem& problem() const { return problem_; }
  bool calls_python() const { return calls_python_; }
  std::string name() const { return problem_.name(); }
  py::array lower() const { return to_array(problem_.lower(), {problem_.dimensions()}); }
  py::array upper() const { return to_array(problem_.upper(), {problem_.dimensions()}); }

  int traverse(visitproc visit, void* arg) const {
    Py_VISIT(objective_.ptr());
    return 0;
  }
  void clear() { py::object gone = std::move(objective_); }

 private:
  double call(const std::vector<double>& x) const {
    if (!objective_) throw std::logic_error("the problem was already freed");
    const py::object argument = to_array(x, {x.size()});
    return as_double(call_python(objective_, argument), "the objective's result");
  }

  py::object objective_;
  et::ContinuousProblem problem_;
  bool calls_python_;
};

// Owns the Python score, as PyContinuousProblem owns its objective.
class PyBinaryProblem {
 public:
  PyBinaryProblem(py::handle n, py::object score, py::handle name)
      : score_(std::move(score)),
        problem_(as_text(name, "name"), as_choice_count(n),
                 [this](const et::BinaryProblem::Choices& x) { return call(x); }),
        calls_python_(true) {
    if (PyCallable_Check(score_.ptr()) == 0) {
      throw py::type_error("score must be callable, not " + type_name(score_));
    }
  }
  explicit PyBinaryProblem(et::BinaryProblem problem) : problem_(std::move(problem)), calls_python_(false) {}
  PyBinaryProblem(const PyBinaryProblem&) = delete;
  PyBinaryProblem& operator=(const PyBinaryProblem&) = delete;

  const et::BinaryProblem& problem() const { return problem_; }
  bool calls_python() const { return calls_python_; }
  std::string name() const { return problem_.name(); }
  std::size_t size() const { return problem_.size(); }

  int traverse(visitproc visit, void* arg) const {
    Py_VISIT(score_.ptr());
    return 0;
  }
  void clear() { py::object gone = std::move(score_); }

 private:
  // A size too large for std::size_t must not wrap around into an allowed one.
  static std::size_t as_choice_count(py::handle n) {
    constexpr std::uint64_t too_large = et::BinaryProblem::MAX_SIZE + 1;
    return static_cast<std::size_t>(std::min(as_unsigned(n, "n"), too_large));
  }

  // Zeros and ones as float64: with uint8, x[0] - x[1] would wrap around.
  double call(const et::BinaryProblem::Choices& x) const {
    if (!score_) throw std::logic_error("the problem was already freed");
    const py::object argument = to_array(std::vector<double>(x.begin(), x.end()), {x.size()});
    return as_double(call_python(score_, argument), "the score's result");
  }

  py::object score_;
  et::BinaryProblem problem_;
  bool calls_python_;
};

// ---- The van ----

// The arguments knapsack_problem() and solve_knapsack() share. The library checks signs and lengths.
struct Van {
  std::vector<std::int64_t> weights;
  std::vector<double> values;
  std::int64_t limit;
};

Van as_van(py::handle weights, py::handle values, py::handle limit) {
  Van van;
  for (const double weight : as_vector(weights, "weights")) {
    van.weights.push_back(as_whole(weight, "weights must be whole numbers"));
  }
  van.values = as_vector(values, "values");
  van.limit = as_whole(as_double(limit, "limit"), "limit must be a whole number");
  return van;
}

std::unique_ptr<PyBinaryProblem> knapsack_problem(py::handle weights, py::handle values, py::handle limit,
                                                  py::handle overweight, py::handle penalty) {
  Van van = as_van(weights, values, limit);
  const std::string rule_name = as_text(overweight, "overweight");
  if (rule_name != "worthless" && rule_name != "penalty") {
    throw py::value_error("overweight must be 'worthless' or 'penalty', not '" + rule_name + "'");
  }
  const et::Overweight rule = rule_name == "penalty" ? et::Overweight::PenaltyPerUnit : et::Overweight::Worthless;
  std::optional<double> per_unit;
  if (!penalty.is_none()) {
    // The library would refuse this too, but in the words of C++.
    if (rule_name != "penalty") throw py::value_error("penalty is only used with overweight='penalty'");
    per_unit = as_double(penalty, "penalty");
  }
  return std::make_unique<PyBinaryProblem>(
      et::knapsack_problem(std::move(van.weights), std::move(van.values), van.limit, rule, per_unit));
}

// Returns (picks, value, weight, proven).
py::tuple solve_knapsack(py::handle weights, py::handle values, py::handle limit) {
  const Van van = as_van(weights, values, limit);
  et::exact::ExactLoad load;
  {
    const Unlocked unlocked;
    load = et::exact::solve_knapsack(van.weights, van.values, van.limit);
  }
  // Zeros and ones as float64, like best_position.
  const std::vector<double> picks(load.picks.begin(), load.picks.end());
  return py::make_tuple(to_array(picks, {picks.size()}), load.value, load.weight, load.proven);
}

// ---- Stations ----

std::unique_ptr<PyContinuousProblem> placement_problem(py::handle homes, py::handle stations) {
  std::vector<et::Point2> places = as_points(homes, "homes");
  const std::size_t station_count = as_count(stations, "stations");
  return std::make_unique<PyContinuousProblem>(et::placement_problem(std::move(places), station_count));
}

// Returns (nearest, km, average, longest).
py::tuple placement_trips(py::handle homes, py::handle layout) {
  const std::vector<et::Point2> places = as_points(homes, "homes");
  const et::PlacementTrips trips = et::placement_trips(places, as_vector(layout, "layout"));
  return py::make_tuple(to_indices(trips.nearest), to_array(trips.km, {trips.km.size()}), trips.average, trips.longest);
}

py::array make_town(py::handle homes, py::handle clusters, py::handle size, py::handle seed) {
  const std::size_t home_count = as_count(homes, "homes");
  const std::size_t cluster_count = as_count(clusters, "clusters");
  const double km = as_double(size, "size");
  return to_array(et::make_town(home_count, cluster_count, km, as_unsigned(seed, "seed")));
}

py::array kmeans_placement(py::handle homes, py::handle stations, py::handle seed, py::handle starts) {
  std::vector<et::Point2> places = as_points(homes, "homes");
  const std::size_t station_count = as_count(stations, "stations");
  const std::uint64_t seed_value = as_unsigned(seed, "seed");
  const std::size_t start_count = as_count(starts, "starts");
  et::detail::KmeansStarts runs(std::move(places), station_count, seed_value, start_count);
  while (!runs.done()) {
    {
      const Unlocked unlocked;
      const auto until = Clock::now() + SLICE;
      do {
        runs.next();
      } while (!runs.done() && Clock::now() < until);
    }
    check_signals();
  }
  const std::vector<double> layout = runs.layout();
  return to_array(layout, {layout.size()});
}

// ---- Signal search ----

// The package's Terrain is a Python class; these are its three fields.
et::Terrain as_terrain(py::handle size_km, py::handle cells, py::handle heights_m) {
  et::Terrain terrain;
  terrain.size_km = as_double(size_km, "terrain.size_km");
  terrain.cells = as_count(cells, "terrain.cells");
  const DoubleArray heights = as_array(heights_m, "terrain.heights_m");
  if (heights.ndim() != 2 || heights.shape(0) != heights.shape(1)) {
    throw py::value_error("terrain.heights_m must have shape (cells + 1, cells + 1), not " + shape_of(heights));
  }
  terrain.heights_m.assign(heights.data(), heights.data() + heights.size());
  return terrain;  // the library checks the rest
}

// Returns (size_km, cells, heights_m).
py::tuple make_terrain(py::handle seed, py::handle size_km, py::handle ridges, py::handle cells) {
  // A negative count must not become 0, which is allowed here.
  if (as_double(ridges, "ridges") < 0.0) throw py::value_error("ridges must not be negative");
  const std::uint64_t seed_value = as_unsigned(seed, "seed");
  const et::Terrain terrain =
      et::make_terrain(seed_value, as_double(size_km, "size_km"), as_count(ridges, "ridges"), as_count(cells, "cells"));
  return py::make_tuple(terrain.size_km, terrain.cells,
                        to_array(terrain.heights_m, {terrain.cells + 1, terrain.cells + 1}));
}

double terrain_height(py::handle size_km, py::handle cells, py::handle heights_m, py::handle x_km, py::handle y_km) {
  return et::terrain_height(as_terrain(size_km, cells, heights_m), as_double(x_km, "x_km"), as_double(y_km, "y_km"));
}

double signal_loss_db(py::handle size_km, py::handle cells, py::handle heights_m, py::handle phone_x,
                      py::handle phone_y, py::handle x, py::handle y) {
  return et::signal_loss_db(as_terrain(size_km, cells, heights_m), as_double(phone_x, "phone_x"),
                            as_double(phone_y, "phone_y"), as_double(x, "x"), as_double(y, "y"));
}

std::unique_ptr<PyContinuousProblem> signal_search_problem(py::handle size_km, py::handle cells, py::handle heights_m,
                                                           py::handle phone_x, py::handle phone_y) {
  return std::make_unique<PyContinuousProblem>(et::signal_search_problem(
      as_terrain(size_km, cells, heights_m), as_double(phone_x, "phone_x"), as_double(phone_y, "phone_y")));
}

py::array signal_field(py::handle size_km, py::handle cells, py::handle heights_m, py::handle phone_x,
                       py::handle phone_y, py::handle n) {
  const et::Terrain terrain = as_terrain(size_km, cells, heights_m);
  const double phone_east = as_double(phone_x, "phone_x");
  const double phone_north = as_double(phone_y, "phone_y");
  const std::size_t side = as_count(n, "n");
  std::vector<double> field;
  {
    const Unlocked unlocked;
    field = et::signal_field(terrain, phone_east, phone_north, side);
  }
  return to_array(field, {side, side});
}

// Returns (points, values, best_values, best_index).
template <class Search>
py::tuple simple_search(py::handle problem, const Search& search) {
  const auto& function = as<PyContinuousProblem>(problem, "problem");
  et::heuristics::SearchTrace trace;
  // A Python objective keeps the lock, and sees Ctrl-C by itself.
  if (function.calls_python()) trace = search(function.problem());
  else run_unlocked([&] { trace = search(function.problem()); });
  const std::size_t count = trace.points.size();
  return py::make_tuple(to_array(trace.points), to_array(trace.values, {count}), to_array(trace.best_values, {count}),
                        to_indices(trace.best_index));
}

py::tuple lane_sweep(py::handle problem, py::handle lanes, py::handle per_lane) {
  const std::size_t lane_count = as_count(lanes, "lanes");
  const std::size_t point_count = as_count(per_lane, "per_lane");
  return simple_search(problem, [&](const et::ContinuousProblem& function) {
    return et::heuristics::lane_sweep(function, lane_count, point_count);
  });
}

py::tuple random_search(py::handle problem, py::handle count, py::handle seed) {
  const std::size_t measurements = as_count(count, "count");
  const std::uint64_t seed_value = as_unsigned(seed, "seed");
  return simple_search(problem, [&](const et::ContinuousProblem& function) {
    return et::heuristics::random_search(function, measurements, seed_value);
  });
}

// ---- Optimizer ----

const char* family_name(et::Family family) {
  switch (family) {
    case et::Family::Evolutionary: return "evolutionary";
    case et::Family::Swarm: return "swarm";
    case et::Family::Ants: return "ants";
    case et::Family::Heuristic: return "heuristic";
  }
  throw std::logic_error("unknown algorithm family");
}

const char* kind_name(et::ProblemKind kind) {
  switch (kind) {
    case et::ProblemKind::Continuous: return "continuous";
    case et::ProblemKind::Graph: return "graph";
    case et::ProblemKind::Binary: return "binary";
  }
  throw std::logic_error("unknown problem kind");
}

py::list algorithms() {
  py::list out;
  for (const et::AlgorithmInfo& info : et::algorithms()) {
    py::dict entry;
    entry["id"] = info.id;
    entry["name"] = info.name;
    entry["family"] = family_name(info.family);
    entry["kind"] = kind_name(info.kind);
    out.append(entry);
  }
  return out;
}

class PyOptimizer {
 public:
  explicit PyOptimizer(const std::string& id) : id_(id) {
    for (const et::AlgorithmInfo& info : et::algorithms()) {
      if (info.id != id) continue;
      if (info.kind == et::ProblemKind::Continuous) continuous_ = et::make_continuous(id);
      if (info.kind == et::ProblemKind::Graph) graph_ = et::make_graph(id);
      if (info.kind == et::ProblemKind::Binary) binary_ = et::make_binary(id);
    }
    if (!continuous_ && !graph_ && !binary_) graph_ = et::make_graph(id);  // throws for an unknown id
    schema_ = base().schema();
  }

  void initialize(py::handle problem, py::handle seed, const py::kwargs& kwargs) {
    const Use use(*this);
    const std::uint64_t seed_value = as_unsigned(seed, "seed");
    const et::Params params = as_params(kwargs);
    if (graph_) {
      // The library copies the problem.
      graph_->initialize(as<et::GraphProblem>(problem, "problem for '" + id_ + "'"), params, seed_value);
      return;
    }
    if (continuous_) {
      const auto& function = as<PyContinuousProblem>(problem, "problem for '" + id_ + "'");
      initialize_keeping(*continuous_, function.problem(), problem, params, seed_value);
      calls_python_ = function.calls_python();  // only now: after a rejected argument the earlier run goes on
      return;
    }
    const auto& choices = as<PyBinaryProblem>(problem, "problem for '" + id_ + "'");
    initialize_keeping(*binary_, choices.problem(), problem, params, seed_value);
    calls_python_ = choices.calls_python();  // only now, as above
  }

  void step(py::handle n) {
    std::uint64_t left = as_unsigned(n, "n");
    const Use use(*this);
    if (!base().initialized()) throw std::logic_error("optimizer: step() called before initialize()");
    et::OptimizerBase& run = base();
    // A run that calls Python code keeps the lock.
    if (calls_python_) {
      for (; left > 0; --left) {
        run.step();
        check_signals();
      }
      return;
    }
    while (left > 0) {
      {
        const Unlocked unlocked;
        const auto until = Clock::now() + SLICE;
        do {
          run.step();
          --left;
        } while (left > 0 && Clock::now() < until);
      }
      check_signals();
    }
  }

  void breed_from(py::handle picks, py::handle keep_picks, py::handle children) {
    std::vector<std::size_t> rows;
    for (const py::handle pick : as_list(picks, "picks")) {
      rows.push_back(as_index(pick, "picks[" + std::to_string(rows.size()) + "]"));
    }
    const bool keep = as_bool(keep_picks, "keep_picks");
    std::vector<et::HandMadeChild> by_hand;
    for (const py::handle child : as_list(children, "children")) {
      const std::string what = "children[" + std::to_string(by_hand.size()) + "]";
      const py::list numbers = as_list(child, what);
      if (numbers.size() != 3) {
        throw py::value_error(what + " must be (parent_a, parent_b, cut), not " + std::to_string(numbers.size()) +
                              " numbers");
      }
      by_hand.push_back({as_index(numbers[0], what + ": parent_a"), as_index(numbers[1], what + ": parent_b"),
                         as_index(numbers[2], what + ": cut")});
    }
    const Use use(*this);
    et::GaBinary& run = breeder("breed_from");
    // No check for Ctrl-C afterwards: by then the new generation is there, and an exception would deny it.
    if (calls_python_) {
      run.breed_from(rows, keep, by_hand);
    } else {
      const Unlocked unlocked;
      run.breed_from(rows, keep, by_hand);
    }
  }

  py::array child_of(py::handle parent_a, py::handle parent_b, py::handle cut) {
    const std::size_t a = as_index(parent_a, "parent_a");
    const std::size_t b = as_index(parent_b, "parent_b");
    const std::size_t at = as_index(cut, "cut");
    const Use use(*this);
    const et::BinaryProblem::Choices child = breeder("child_of").child_of(a, b, at);
    return to_array(std::vector<double>(child.begin(), child.end()), {child.size()});
  }

  void set_explain(py::handle on) {
    const bool record = as_bool(on, "on");
    const Use use(*this);
    base().set_explain(record);
  }

  py::list schema() const {
    py::list out;
    for (const et::ParamSpec& spec : schema_) {
      const bool integer = spec.type == et::ParamType::Integer;
      const auto number = [integer](double value) -> py::object {
        if (integer) return py::int_(static_cast<long long>(value));
        return py::float_(value);
      };
      py::dict entry;
      entry["name"] = spec.name;
      entry["type"] = integer ? "integer" : "real";
      entry["min"] = number(spec.min);
      entry["max"] = number(spec.max);
      entry["default"] = number(spec.default_value);
      entry["description"] = spec.description;
      out.append(entry);
    }
    return out;
  }

  py::dict population() {
    const Use use(*this);
    const et::Population pop = base().population();
    const std::size_t agents = pop.size();
    py::dict channels;
    for (const et::Channel& channel : pop.channels) {
      std::vector<std::size_t> shape = {channel.stride};
      if (channel.scope == et::ChannelScope::Agent) {
        shape = {agents, channel.stride};
      } else if (channel.name == "pheromone") {
        const std::size_t stops = graph_->problem().size();
        shape = {stops, stops};
      } else if (channel.name == "food_positions") {
        shape = {channel.stride / pop.dimensions, pop.dimensions};
      }
      channels[py::str(channel.name)] = to_array(channel.data, std::move(shape));
    }
    py::dict out;
    out["positions"] = to_array(pop.positions, {agents, pop.dimensions});
    out["fitness"] = to_array(pop.fitness, {agents});
    std::size_t longest = 1;
    for (const std::string& name : pop.role_names) longest = std::max(longest, name.size());
    const py::dtype text("U" + std::to_string(longest));  // the same type whichever roles are taken
    py::list roles;
    for (const std::uint8_t role : pop.roles) roles.append(pop.role_names.at(role));
    out["roles"] = call_python(py::module_::import("numpy").attr("array"), roles, text);
    out["role_names"] = pop.role_names;
    out["channels"] = channels;
    return out;
  }

  py::array best_position() {
    const Use use(*this);
    const std::vector<double> position = base().best().position;
    // A tour is a list of stops, ready to index with.
    if (graph_) return to_indices(position);
    return to_array(position, {position.size()});
  }

  double best_fitness() {
    const Use use(*this);
    return base().best().fitness;
  }

  std::size_t iteration() {
    const Use use(*this);
    return base().iteration();
  }

  int traverse(visitproc visit, void* arg) const {
    Py_VISIT(problem_.ptr());
    return 0;
  }
  void clear() {
    // A new optimizer forgets the copy that points into the problem.
    if (continuous_) {
      continuous_ = et::make_continuous(id_);
    } else if (binary_) {
      binary_ = et::make_binary(id_);
    } else {
      return;
    }
    py::object gone = std::move(problem_);
  }

 private:
  // One call at a time. A second one, from another thread or from the objective or score, fails instead of waiting:
  // waiting for a thread that itself waits for the interpreter lock would never end.
  class Use {
   public:
    explicit Use(PyOptimizer& optimizer) : busy_(optimizer.busy_) {
      if (busy_.exchange(true)) {
        throw std::runtime_error(
            "optimizer: already in use by a call that has not finished, in another thread or around the objective or "
            "score");
      }
    }
    ~Use() { busy_ = false; }
    Use(const Use&) = delete;
    Use& operator=(const Use&) = delete;

   private:
    std::atomic<bool>& busy_;
  };

  static bool as_bool(py::handle value, const std::string& what) {
    if (!PyBool_Check(value.ptr())) throw py::type_error(what + " must be a bool, not " + type_name(value));
    return value.ptr() == Py_True;
  }

  // The optimizer whose parents one can choose.
  et::GaBinary& breeder(const std::string& call) const {
    auto* ga = dynamic_cast<et::GaBinary*>(binary_.get());
    if (ga == nullptr) throw py::type_error("optimizer: " + call + "() needs 'ga_binary', not '" + id_ + "'");
    if (!ga->initialized()) throw std::logic_error("optimizer: " + call + "() called before initialize()");
    return *ga;
  }

  et::OptimizerBase& base() const {
    if (continuous_) return *continuous_;
    if (graph_) return *graph_;
    return *binary_;
  }

  // The library's copy of the problem points into the Python object `owner`, which must therefore live as long as the
  // copy does.
  template <class Run, class Problem>
  void initialize_keeping(Run& optimizer, const Problem& problem, py::handle owner, const et::Params& params,
                          std::uint64_t seed) {
    py::object previous = std::exchange(problem_, py::reinterpret_borrow<py::object>(owner));
    try {
      optimizer.initialize(problem, params, seed);
    } catch (...) {
      // An unknown parameter or one out of range is found before anything changes, and an earlier run stays as it was.
      if (optimizer.initialized()) problem_ = std::move(previous);
      else problem_ = py::object();
      throw;
    }
  }

  // The library checks names, ranges and whole numbers.
  static et::Params as_params(const py::kwargs& kwargs) {
    et::Params params;
    for (const auto& item : kwargs) {
      const std::string name = as_text(item.first, "parameter name");
      params.set(name, as_double(item.second, "parameter '" + name + "'"));
    }
    return params;
  }

  std::string id_;
  py::object problem_;  // keeps a continuous or binary problem alive; empty for graph problems
  std::unique_ptr<et::ContinuousOptimizer> continuous_;  // one of these three is set
  std::unique_ptr<et::GraphOptimizer> graph_;
  std::unique_ptr<et::BinaryOptimizer> binary_;
  bool calls_python_ = false;  // whether the run's objective or score is Python code
  et::ParamSchema schema_;
  std::atomic<bool> busy_{false};
};

// Lets Python's garbage collector follow the references T holds.
template <class T>
py::custom_type_setup garbage_collected() {
  return py::custom_type_setup([](PyHeapTypeObject* heap_type) {
    PyTypeObject* type = &heap_type->ht_type;
    type->tp_flags |= Py_TPFLAGS_HAVE_GC;
    type->tp_traverse = [](PyObject* self, visitproc visit, void* arg) {
      Py_VISIT(Py_TYPE(self));
      if (!py::detail::is_holder_constructed(self)) return 0;
      return py::cast<const T&>(py::handle(self)).traverse(visit, arg);
    };
    type->tp_clear = [](PyObject* self) {
      if (py::detail::is_holder_constructed(self)) py::cast<T&>(py::handle(self)).clear();
      return 0;
    };
  });
}

// Wraps a method so that `self` is checked like any other argument.
template <class T, class Result, class... Args>
auto method(Result (T::*call)(Args...)) {
  return [call](py::handle self, Args... args) -> Result { return (as<T>(self, "self").*call)(args...); };
}
template <class T, class Result, class... Args>
auto method(Result (T::*call)(Args...) const) {
  return [call](py::handle self, Args... args) -> Result { return (as<T>(self, "self").*call)(args...); };
}

// ---- Exact solver ----

// The time limit of solve_exact ran out in the middle of its first node.
struct OutOfTime {};

// Returns (tour, length, proven).
py::tuple solve_exact(py::handle problem, py::handle max_seconds) {
  const et::GraphProblem& map = as<et::GraphProblem>(problem, "problem");
  const double seconds = as_double(max_seconds, "max_seconds");
  if (!(seconds >= 0.0)) throw py::value_error("max_seconds must be 0 or more");
  const auto start = Clock::now();
  const auto elapsed = [start] { return std::chrono::duration<double>(Clock::now() - start).count(); };

  std::optional<et::exact::BranchAndBound> solver;
  run_unlocked([&] {
    // A good first tour makes the search faster, and is the answer when the time runs out early.
    et::Tour tour = et::heuristics::nearest_neighbour(map);
    et::heuristics::local_search(map, et::heuristics::NeighbourLists(map), tour);
    solver.emplace(map, std::move(tour));
  });
  // The time per node grows with the map, so the slices start small and grow only while they are quick.
  std::size_t nodes = 1;
  bool first = true;
  while (!solver->done() && elapsed() < seconds) {
    const auto slice_start = Clock::now();
    // The first node is far slower than the others, so the time limit ends it in the middle. The solver cannot go on
    // after that, but it still has the starting tour.
    try {
      run_unlocked([&] { solver->run(nodes); },
                   [&] {
                     if (first && elapsed() >= seconds) throw OutOfTime{};
                   });
    } catch (const OutOfTime&) {
      break;
    }
    first = false;
    check_signals();
    if (Clock::now() - slice_start < SLICE) nodes = std::min(nodes * 2, MAX_SLICE_NODES);
    else nodes = std::max<std::size_t>(nodes / 2, 1);
  }
  return py::make_tuple(to_indices(solver->best_tour()), solver->best_length(), solver->done());
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.attr("__version__") = et::VERSION;

  py::class_<et::GraphProblem>(m, "GraphProblem", "A round trip through points on a map.")
      .def(py::init(&make_graph_problem), py::arg("points"), py::arg("costs") = py::none(), py::arg("name") = "tour",
           "points: shape (n, 2), at least 3. costs: shape (n, n), costs[i, j] from i to j; the straight-line "
           "distances if left out.")
      .def_property_readonly("name", &graph_name)
      .def_property_readonly("points", &graph_points, "A copy, shape (n, 2).")
      .def_property_readonly("costs", &graph_costs, "A copy, shape (n, n).");

  py::class_<PyContinuousProblem>(m, "ContinuousProblem", "A function to minimise inside a box.",
                                  garbage_collected<PyContinuousProblem>())
      .def(py::init<py::handle, py::handle, py::object, py::handle>(), py::arg("lower"), py::arg("upper"),
           py::arg("objective"), py::arg("name") = "function",
           "lower, upper: the box, one number per dimension. objective: called with an array of shape (dims,), returns "
           "a number.")
      .def_property_readonly("name", method(&PyContinuousProblem::name))
      .def_property_readonly("lower", method(&PyContinuousProblem::lower), "A copy, shape (dims,).")
      .def_property_readonly("upper", method(&PyContinuousProblem::upper), "A copy, shape (dims,).");

  py::class_<PyBinaryProblem>(m, "BinaryProblem", "n yes/no choices and a score to minimise.",
                              garbage_collected<PyBinaryProblem>())
      .def(py::init<py::handle, py::object, py::handle>(), py::arg("n"), py::arg("score"), py::arg("name") = "choices",
           "n: the number of choices, 1 to 10000. score: gets its own float64 array of shape (n,) with 0.0 and 1.0 and "
           "returns a number; lower is better. Use x.astype(bool) to index with it.")
      .def_property_readonly("name", method(&PyBinaryProblem::name))
      .def_property_readonly("size", method(&PyBinaryProblem::size), "The number of choices.");

  py::class_<PyOptimizer>(m, "Optimizer", "One algorithm, run step by step. Create it with make().",
                          garbage_collected<PyOptimizer>())
      .def("initialize", method(&PyOptimizer::initialize), py::arg("problem"), py::arg("seed"),
           "Start a new run. schema() lists the parameters.")
      .def("step", method(&PyOptimizer::step), py::arg("n") = 1, "Run n iterations.")
      .def("breed_from", method(&PyOptimizer::breed_from), py::arg("picks"), py::arg("keep_picks") = false,
           py::arg("children") = py::tuple(),
           "ga_binary only: breed the next generation from the individuals you pick, in place of a step.")
      .def("child_of", method(&PyOptimizer::child_of), py::arg("parent_a"), py::arg("parent_b"), py::arg("cut"),
           "ga_binary only: the child of two individuals, cut before choice `cut`. Changes nothing.")
      .def("set_explain", method(&PyOptimizer::set_explain), py::arg("on"),
           "Record the numbers behind each step, in channels named explain_*.")
      .def("schema", method(&PyOptimizer::schema), "The parameters: name, type, min, max, default and description.")
      .def("population", method(&PyOptimizer::population),
           "A copy of the current agents: positions, fitness, roles, role_names and channels.")
      .def_property_readonly("best_position", method(&PyOptimizer::best_position),
                             "The best point so far, or for graph problems the best tour as stop indices.")
      .def_property_readonly("best_fitness", method(&PyOptimizer::best_fitness),
                             "Its value or length; lower is better.")
      .def_property_readonly("iteration", method(&PyOptimizer::iteration), "Iterations since initialize().");

  // Users import them from the package, and that is where messages should point.
  for (const char* name : {"GraphProblem", "ContinuousProblem", "BinaryProblem", "Optimizer"}) {
    m.attr(name).attr("__module__") = "ethorithm";
  }

  m.def("algorithms", &algorithms, "Every algorithm: id, name, family and kind of problem.");
  m.def(
      "make", [](py::handle id) { return std::make_unique<PyOptimizer>(as_text(id, "id")); }, py::arg("id"),
      "Create the optimizer with this id; algorithms() lists them.");
  m.def("random_tour", &random_tour, py::arg("n"), py::arg("seed"), "n random stops in a 10 x 10 square.");
  m.def("read_tsplib", &read_tsplib, py::arg("data"));
  m.def("solve_exact", &solve_exact, py::arg("problem"), py::arg("max_seconds"));
  m.def("knapsack_problem", &knapsack_problem, py::arg("weights"), py::arg("values"), py::arg("limit"),
        py::arg("overweight") = "worthless", py::arg("penalty") = py::none(),
        "Pack the van: choice i puts parcel i in. A load within the limit costs minus its value. overweight: "
        "'worthless' or 'penalty' (penalty per unit of weight over the limit).");
  m.def("solve_knapsack", &solve_knapsack, py::arg("weights"), py::arg("values"), py::arg("limit"));
  m.def("placement_problem", &placement_problem, py::arg("homes"), py::arg("stations"),
        "Place the stations: the average straight-line trip in km from each home to its nearest station. homes: shape "
        "(n, 2). A layout is x0, y0, x1, y1, ...");
  m.def("placement_trips", &placement_trips, py::arg("homes"), py::arg("layout"));
  m.def("make_town", &make_town, py::arg("homes"), py::arg("clusters"), py::arg("size"), py::arg("seed"),
        "A made-up town: homes in clusters of uneven size in a square of size x size km. Shape (homes, 2).");
  m.def("kmeans_placement", &kmeans_placement, py::arg("homes"), py::arg("stations"), py::arg("seed"),
        py::arg("starts") = 10,
        "Stations at the centres of the groups of homes that k-means finds: a simple rule, not the best layout.");
  // Called by the functions of the same names in the package, which take and return its classes.
  m.def("make_terrain", &make_terrain, py::arg("seed"), py::arg("size_km"), py::arg("ridges"), py::arg("cells"));
  m.def("terrain_height", &terrain_height);
  m.def("signal_loss_db", &signal_loss_db);
  m.def("signal_search_problem", &signal_search_problem);
  m.def("signal_field", &signal_field);
  m.def("lane_sweep", &lane_sweep, py::arg("problem"), py::arg("lanes"), py::arg("per_lane"));
  m.def("random_search", &random_search, py::arg("problem"), py::arg("count"), py::arg("seed"));
}
