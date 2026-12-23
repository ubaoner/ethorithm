#include "ethorithm/problems/tsplib.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace ethorithm {
namespace tsplib {

namespace {

constexpr double TWO_PI = 6.283185307179586;
// Beyond this the squares in a distance could overflow.
constexpr double MAX_COORDINATE = 1e150;
constexpr double MAX_LATITUDE = 90.0;
constexpr double MAX_LONGITUDE = 360.0;  // some maps count eastwards all the way round

[[noreturn]] void fail(std::string_view field, std::size_t line, const std::string& what) {
  throw std::invalid_argument(std::string(field) + " (line " + std::to_string(line) + "): " + what);
}

// File text for an error message: short, and plain ASCII whatever the file holds.
std::string quote(std::string_view text) {
  constexpr std::size_t LONGEST = 40;
  std::string out = "\"";
  for (const char c : text.substr(0, LONGEST)) out += c >= ' ' && c <= '~' ? c : '?';
  return out + (text.size() > LONGEST ? "...\"" : "\"");
}

// Characters are classified by hand: the <cctype> functions follow the user's locale.
bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_letter(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

std::string_view trim(std::string_view text) {
  while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
  while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
  return text;
}

// Cuts the first word off text; empty when none is left.
std::string_view take_word(std::string_view& text) {
  while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
  std::size_t size = 0;
  while (size < text.size() && !is_space(text[size])) ++size;
  const std::string_view word = text.substr(0, size);
  text.remove_prefix(size);
  return word;
}

bool ends_with(std::string_view text, std::string_view end) {
  return text.size() >= end.size() && text.substr(text.size() - end.size()) == end;
}

// Reads a whole number. Anything above `most` gives most + 1, so no number is too long.
bool parse_whole(std::string_view word, std::size_t most, std::size_t& value) {
  if (word.empty()) return false;
  value = 0;
  for (const char c : word) {
    if (!is_digit(c)) return false;
    value = std::min(value * 10 + static_cast<std::size_t>(c - '0'), most + 1);
  }
  return true;
}

// Reads decimal numbers the same way in every locale. (std::from_chars would, but some standard libraries still
// lack it for double.)
class NumberParser {
 public:
  NumberParser() { stream_.imbue(std::locale::classic()); }

  // False unless word is one finite number.
  bool parse(std::string_view word, double& value) {
    // Checked by hand first, because standard libraries differ on "inf", "nan" and "0x10".
    std::size_t i = 0;
    const auto digits = [&] {
      const std::size_t start = i;
      while (i < word.size() && is_digit(word[i])) ++i;
      return i - start;
    };
    const auto sign = [&] {
      if (i < word.size() && (word[i] == '+' || word[i] == '-')) ++i;
    };
    if (word.size() <= 15 && digits() == word.size() && i > 0) {  // the usual case in a matrix; exact in a double
      value = 0.0;
      for (const char c : word) value = value * 10.0 + (c - '0');
      return true;
    }
    i = 0;
    sign();
    std::size_t count = digits();
    if (i < word.size() && word[i] == '.') {
      ++i;
      count += digits();
    }
    if (count == 0) return false;
    if (i < word.size() && (word[i] == 'e' || word[i] == 'E')) {
      ++i;
      sign();
      if (digits() == 0) return false;
    }
    if (i != word.size()) return false;
    stream_.clear();
    stream_.str(std::string(word));
    return (stream_ >> value) && std::isfinite(value);
  }

 private:
  std::istringstream stream_;
};

// ---- distances: the format's formulas, on coordinates as written ----

double euc_2d(const Point2& a, const Point2& b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  return std::floor(std::sqrt(dx * dx + dy * dy) + 0.5);
}

double ceil_2d(const Point2& a, const Point2& b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  return std::ceil(std::sqrt(dx * dx + dy * dy));
}

double att(const Point2& a, const Point2& b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  const double r = std::sqrt((dx * dx + dy * dy) / 10.0);
  const double rounded = std::floor(r + 0.5);
  return rounded < r ? rounded + 1.0 : rounded;
}

// Takes latitude and longitude in radians, from geo_radians.
double geo(const Point2& a, const Point2& b) {
  const double q1 = std::cos(a.y - b.y);
  const double q2 = std::cos(a.x - b.x);
  const double q3 = std::cos(a.x + b.x);
  // Rounding can push the cosine just outside [-1, 1], where acos gives NaN.
  const double cosine = std::clamp(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3), -1.0, 1.0);
  return std::floor(6378.388 * std::acos(cosine) + 1.0);
}

// Degrees.minutes to radians, with the format's own short PI. Truncating the degrees is deliberate: the TSPLIB
// document rounds them (nint), but the published optima need truncation.
double geo_radians(double coordinate) {
  const double degrees = std::trunc(coordinate);
  const double minutes = coordinate - degrees;
  return 3.141592 * (degrees + 5.0 * minutes / 3.0) / 180.0;
}

using Distance = double (*)(const Point2&, const Point2&);

// Null for EXPLICIT and for types this reader does not know.
Distance distance_for(std::string_view weight_type) {
  if (weight_type == "EUC_2D") return euc_2d;
  if (weight_type == "CEIL_2D") return ceil_2d;
  if (weight_type == "ATT") return att;
  if (weight_type == "GEO") return geo;
  return nullptr;
}

std::vector<double> distances(const std::vector<Point2>& points, Distance distance) {
  const std::size_t n = points.size();
  std::vector<double> cost(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) cost[i * n + j] = cost[j * n + i] = distance(points[i], points[j]);
  }
  return cost;
}

// ---- explicit matrices ----

bool known_format(std::string_view format) {
  return format == "FULL_MATRIX" || format == "UPPER_ROW" || format == "LOWER_ROW" || format == "UPPER_DIAG_ROW" ||
         format == "LOWER_DIAG_ROW";
}

std::size_t weight_count(std::string_view format, std::size_t n) {
  if (format == "FULL_MATRIX") return n * n;
  return ends_with(format, "_DIAG_ROW") ? n * (n + 1) / 2 : n * (n - 1) / 2;
}

// Whether the index-th listed weight is a stop's cost to itself.
bool on_diagonal(std::string_view format, std::size_t n, std::size_t index) {
  if (format == "FULL_MATRIX") return index % (n + 1) == 0;
  if (!ends_with(format, "_DIAG_ROW")) return false;
  const bool upper = format.substr(0, 5) == "UPPER";
  for (std::size_t row = 0; row < n; ++row) {
    const std::size_t size = upper ? n - row : row + 1;
    if (index < size) return index == (upper ? 0 : size - 1);
    index -= size;
  }
  return false;
}

// Spreads the listed weights over a full matrix, with 0 on the diagonal: files put anything there.
std::vector<double> full_matrix(std::string_view format, std::size_t n, std::vector<double> weights) {
  if (format == "FULL_MATRIX") {
    for (std::size_t i = 0; i < n; ++i) weights[i * n + i] = 0.0;
    return weights;
  }
  const bool upper = format.substr(0, 5) == "UPPER";
  const std::size_t diagonal = ends_with(format, "_DIAG_ROW") ? 1 : 0;
  std::vector<double> cost(n * n, 0.0);
  std::size_t next = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t begin = upper ? i + 1 - diagonal : 0;
    const std::size_t end = upper ? n : i + diagonal;
    for (std::size_t j = begin; j < end; ++j, ++next) {
      if (i != j) cost[i * n + j] = cost[j * n + i] = weights[next];
    }
  }
  return cost;
}

std::vector<Point2> on_a_circle(std::size_t n) {
  std::vector<Point2> points;
  points.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double a = TWO_PI * static_cast<double>(i) / static_cast<double>(n);
    points.push_back({std::cos(a), std::sin(a)});
  }
  return points;
}

// ---- the file ----

class Reader {
 public:
  explicit Reader(std::istream& in) : in_(in) {}

  GraphProblem read() {
    while (next_line()) {
      if (text_ == "EOF") break;
      const std::size_t colon = text_.find(':');
      const std::string key(trim(text_.substr(0, colon)));
      if (colon == std::string_view::npos) {
        section(key);
      } else {
        header(key, trim(text_.substr(colon + 1)));
      }
    }
    if (in_.bad()) throw std::invalid_argument("the file cannot be read");
    if (line_ == 0) throw std::invalid_argument("the file is empty");
    return build();
  }

 private:
  // Moves to the next line that is not blank; false at the end of the file.
  bool next_line() {
    while (std::getline(in_, buffer_)) {
      ++line_;
      text_ = buffer_;
      // Some Windows editors start a file with a byte order mark.
      if (line_ == 1 && text_.substr(0, 3) == "\xEF\xBB\xBF") text_.remove_prefix(3);
      text_ = trim(text_);
      if (!text_.empty()) return true;
    }
    text_ = {};
    return false;
  }

  void header(const std::string& key, std::string_view value) {
    std::string_view rest = value;
    const std::string word(take_word(rest));
    // Some files add a remark, as in "TYPE: TSP (M.~Hofmeister)". Any other text may change the meaning.
    rest = trim(rest);
    const bool plain = rest.empty() || rest.front() == '(';
    if (key == "NAME") {
      name_ = value;
    } else if (key == "TYPE") {
      once(key);
      if (!plain || (word != "TSP" && word != "ATSP")) unsupported(key, value);
      type_ = word;
    } else if (key == "DIMENSION") {
      once(key);
      if (!parse_whole(value, MAX_STOPS, n_)) fail(key, line_, "must be a whole number, got " + quote(value));
      if (n_ < 3) fail(key, line_, "a tour needs at least 3 stops, got " + quote(value));
      if (n_ > MAX_STOPS) {
        fail(key, line_, "at most " + std::to_string(MAX_STOPS) + " stops are supported, got " + quote(value));
      }
    } else if (key == "EDGE_WEIGHT_TYPE") {
      once(key);
      if (!plain || (word != "EXPLICIT" && !distance_for(word))) unsupported(key, value);
      weight_type_ = word;
    } else if (key == "EDGE_WEIGHT_FORMAT") {
      // Not judged yet: it means nothing in a map of coordinates, where files write FUNCTION or leave it out.
      once(key);
      format_ = plain ? word : std::string(value);
      format_line_ = line_;
    } else if (key == "CAPACITY" || key == "EDGE_DATA_FORMAT" || key == "FIXED_EDGES") {
      fail(key, line_, "unsupported, and the answer could be wrong without it");
    } else if (ends_with(key, "_SECTION")) {
      section(key);
    } else if (key.empty() || !is_letter(key[0]) || std::any_of(key.begin(), key.end(), is_space)) {
      unexpected();  // not a key at all, so perhaps damaged data
    }
  }

  // Some files put a colon after a section's name; its data still starts on the next line.
  void section(const std::string& key) {
    if (key == "NODE_COORD_SECTION") {
      read_points(key, nodes_);
    } else if (key == "DISPLAY_DATA_SECTION") {
      read_points(key, display_);
    } else if (key == "EDGE_WEIGHT_SECTION") {
      read_weights(key);
    } else if (ends_with(key, "_SECTION") || key == "FIXED_EDGES") {
      fail(quote(key), line_, "unsupported section, and the answer could be wrong without it");
    } else {
      unexpected();
    }
  }

  // One line per stop, in any order: its number from 1 to n, then x and y.
  void read_points(const std::string& key, std::vector<Point2>& points) {
    begin_data(key);
    points.resize(n_);
    std::vector<char> seen(n_, 0);
    for (std::size_t count = 0; count < n_; ++count) {
      if (!next_line() || text_ == "EOF") too_few(key, count, n_, "lines");
      std::string_view rest = text_;
      const std::string_view number = take_word(rest);
      const std::string_view x = take_word(rest);
      const std::string_view y = take_word(rest);
      if (y.empty() || !trim(rest).empty()) fail(key, line_, "expected a stop's number, x and y, got " + quote(text_));
      std::size_t stop = 0;
      if (!parse_whole(number, n_, stop) || stop < 1 || stop > n_) {
        fail(key, line_, "stops are numbered 1 to " + std::to_string(n_) + ", got " + quote(number));
      }
      if (seen[stop - 1]) fail(key, line_, "stop " + std::to_string(stop) + " appears twice");
      seen[stop - 1] = 1;
      const Point2 point{coordinate(key, x), coordinate(key, y)};
      points[stop - 1] = point;
      // Judged in build(): only GEO has such limits, and the file may name its distance later.
      if (&points == &nodes_ && off_earth_line_ == 0 &&
          (std::fabs(point.x) > MAX_LATITUDE || std::fabs(point.y) > MAX_LONGITUDE)) {
        off_earth_line_ = line_;
        off_earth_ = quote(text_);
      }
    }
  }

  double coordinate(const std::string& key, std::string_view word) {
    double value = 0.0;
    if (!numbers_.parse(word, value) || std::fabs(value) > MAX_COORDINATE) {
      fail(key, line_, "a coordinate must be a number of reasonable size, got " + quote(word));
    }
    return value;
  }

  // The numbers may wrap at any point, so only their count says where the section ends.
  void read_weights(const std::string& key) {
    begin_data(key);
    weights_line_ = line_;
    if (format_.empty()) fail(key, line_, "needs EDGE_WEIGHT_FORMAT before it");
    if (!known_format(format_)) fail("EDGE_WEIGHT_FORMAT", format_line_, "unsupported " + quote(format_));
    const std::size_t expected = weight_count(format_, n_);
    // Grows with the numbers found: a short file cannot claim much memory.
    while (weights_.size() < expected) {
      if (!next_line() || text_ == "EOF") too_few(key, weights_.size(), expected, "numbers");
      std::string_view rest = text_;
      for (std::string_view word = take_word(rest); !word.empty(); word = take_word(rest)) {
        if (weights_.size() == expected) {
          fail(key, line_, "expected " + std::to_string(expected) + " numbers, then found " + quote(word));
        }
        double value = 0.0;
        if (!numbers_.parse(word, value) || (value < 0.0 && !on_diagonal(format_, n_, weights_.size()))) {
          fail(key, line_, "a weight must be a finite number, 0 or more, got " + quote(word));
        }
        weights_.push_back(value);
      }
    }
  }

  GraphProblem build() {
    need(!type_.empty(), "TYPE");
    need(n_ > 0, "DIMENSION");
    need(!weight_type_.empty(), "EDGE_WEIGHT_TYPE");
    const Distance distance = distance_for(weight_type_);
    if (distance) {
      need(!nodes_.empty(), "NODE_COORD_SECTION");
      if (weights_line_ > 0) {
        fail("EDGE_WEIGHT_SECTION", weights_line_, "needs EDGE_WEIGHT_TYPE EXPLICIT, not " + weight_type_);
      }
      std::vector<Point2> at = nodes_;
      if (distance == geo) {
        if (off_earth_line_ > 0) {
          fail("NODE_COORD_SECTION", off_earth_line_,
               "GEO needs a latitude within +-90 and a longitude within +-360, got " + off_earth_);
        }
        for (Point2& p : at) p = {geo_radians(p.x), geo_radians(p.y)};
      }
      return GraphProblem(std::move(name_), std::move(nodes_), distances(at, distance));
    }
    need(weights_line_ > 0, "EDGE_WEIGHT_SECTION");
    std::vector<Point2> points = !display_.empty() ? std::move(display_) : std::move(nodes_);
    if (points.empty()) points = on_a_circle(n_);
    GraphProblem problem(std::move(name_), std::move(points), full_matrix(format_, n_, std::move(weights_)));
    if (type_ == "TSP" && !problem.is_symmetric()) {
      fail("EDGE_WEIGHT_SECTION", weights_line_, "costs differ by direction, which needs TYPE ATSP, not TSP");
    }
    return problem;
  }

  void once(const std::string& key) {
    if (!seen_.insert(key).second) fail(key, line_, "appears twice");
  }

  void begin_data(const std::string& key) {
    once(key);
    if (text_.back() != ':' && text_ != key) {
      fail(key, line_, "its data must start on the next line, got " + quote(text_));
    }
    if (n_ == 0) fail(key, line_, "needs DIMENSION before it");
  }

  void need(bool present, std::string_view field) const {
    if (!present) fail(field, line_, "missing at the end of the file");
  }

  [[noreturn]] void unsupported(const std::string& key, std::string_view value) const {
    fail(key, line_, "unsupported " + quote(value));
  }

  [[noreturn]] void unexpected() const {
    fail("the file", line_, "expected \"KEY: value\" or a section, got " + quote(text_));
  }

  [[noreturn]] void too_few(const std::string& key, std::size_t found, std::size_t expected, const char* what) const {
    fail(key, line_, std::string(text_ == "EOF" ? "EOF" : "the file ends") + " after " + std::to_string(found) +
                         " of " + std::to_string(expected) + " " + what);
  }

  std::istream& in_;
  std::string buffer_;     // the current line
  std::string_view text_;  // the same without the space around it; empty at the end of the file
  std::size_t line_ = 0;
  NumberParser numbers_;
  std::set<std::string> seen_;  // fields that may appear once

  std::string name_ = "tsplib";
  std::string type_;
  std::string weight_type_;
  std::string format_;
  std::size_t format_line_ = 0;
  std::size_t n_ = 0;
  std::vector<Point2> nodes_;
  std::size_t off_earth_line_ = 0;  // the first stop in nodes_ that GEO cannot place; 0: none
  std::string off_earth_;
  std::vector<Point2> display_;
  std::vector<double> weights_;
  std::size_t weights_line_ = 0;  // 0: no EDGE_WEIGHT_SECTION
};

}  // namespace

GraphProblem read(std::istream& in) { return Reader(in).read(); }

GraphProblem load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::invalid_argument(path + ": the file cannot be opened");
  try {
    return read(in);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(path + ": " + e.what());
  }
}

}  // namespace tsplib
}  // namespace ethorithm
