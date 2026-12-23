#include <gtest/gtest.h>

#include <clocale>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ethorithm/exact/branch_and_bound.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsplib.hpp"

using namespace ethorithm;

namespace {

GraphProblem parse(const std::string& text) {
  std::istringstream in(text);
  return tsplib::read(in);
}

// A map of node coordinates, given as the lines of its NODE_COORD_SECTION.
std::string coordinates(const std::string& weight_type, const std::string& dimension, const std::string& nodes) {
  return "NAME: small\nTYPE: TSP\nDIMENSION: " + dimension + "\nEDGE_WEIGHT_TYPE: " + weight_type +
         "\nNODE_COORD_SECTION\n" + nodes + "EOF\n";
}

std::string matrix(const std::string& type, const std::string& format, const std::string& dimension,
                   const std::string& weights) {
  return "NAME: small\nTYPE: " + type + "\nDIMENSION: " + dimension +
         "\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: " + format + "\nEDGE_WEIGHT_SECTION\n" + weights + "EOF\n";
}

// The message read() throws, or "" when it accepts the text.
std::string error_of(const std::string& text) {
  try {
    parse(text);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const char* const TRIANGLE = "1 0 0\n2 3 4\n3 1 1\n";
const char* const FULL = "0 1 2 3\n1 0 4 5\n2 4 0 6\n3 5 6 0\n";

// Restores the C and C++ locales, whatever happens in the test.
class LocaleGuard {
 public:
  LocaleGuard() : c_(std::setlocale(LC_ALL, nullptr)) {}
  ~LocaleGuard() {
    std::locale::global(cpp_);
    std::setlocale(LC_ALL, c_.c_str());
  }
  LocaleGuard(const LocaleGuard&) = delete;
  LocaleGuard& operator=(const LocaleGuard&) = delete;

 private:
  std::locale cpp_;
  std::string c_;
};

struct CommaDecimals : std::numpunct<char> {
  char do_decimal_point() const override { return ','; }
  char do_thousands_sep() const override { return '.'; }
  std::string do_grouping() const override { return "\3"; }
};

}  // namespace

TEST(Tsplib, Euc2dRounds) {
  const GraphProblem p = parse(coordinates("EUC_2D", "3", TRIANGLE));
  EXPECT_EQ(p.name(), "small");
  ASSERT_EQ(p.size(), 3u);
  EXPECT_EQ(p.cost(0, 1), 5.0);
  EXPECT_EQ(p.cost(0, 2), 1.0);  // 1.41
  EXPECT_EQ(p.cost(1, 2), 4.0);  // 3.61
  EXPECT_EQ(p.cost(0, 0), 0.0);
  EXPECT_TRUE(p.is_symmetric());
  EXPECT_EQ(p.points()[1].x, 3.0);
  EXPECT_EQ(p.points()[1].y, 4.0);
}

TEST(Tsplib, Ceil2dRoundsUp) {
  const GraphProblem p = parse(coordinates("CEIL_2D", "3", TRIANGLE));
  EXPECT_EQ(p.cost(0, 2), 2.0);
  EXPECT_EQ(p.cost(0, 1), 5.0);  // already whole
}

TEST(Tsplib, AttPseudoEuclidean) {
  const GraphProblem p = parse(coordinates("ATT", "4", "1 0 0\n2 10 0\n3 1 1\n4 30 10\n"));
  EXPECT_EQ(p.cost(0, 1), 4.0);
  EXPECT_EQ(p.cost(0, 2), 1.0);
  EXPECT_EQ(p.cost(0, 3), 10.0);
}

TEST(Tsplib, GeoMatchesBurma14) {
  const GraphProblem p =
      parse(coordinates("GEO", "4", "1 16.47 96.10\n2 16.47 94.44\n3 -16.47 -83.90\n4 16.47 96.10\n"));
  EXPECT_EQ(p.cost(0, 1), 153.0);
  EXPECT_EQ(p.cost(0, 3), 1.0);  // the format's formula adds 1 before it cuts off the fraction
  EXPECT_EQ(p.cost(0, 0), 0.0);
  // Almost the other side of the earth. Rounding the degrees, as the format's document says, would give 20039.
  EXPECT_EQ(p.cost(0, 2), 19968.0);
}

TEST(Tsplib, ExplicitFormatsAgree) {
  const GraphProblem full = parse(matrix("TSP", "FULL_MATRIX", "4", FULL));
  EXPECT_EQ(full.costs(), (std::vector<double>{0, 1, 2, 3, 1, 0, 4, 5, 2, 4, 0, 6, 3, 5, 6, 0}));
  const std::vector<std::pair<std::string, std::string>> others{{"UPPER_ROW", "1 2 3\n4 5\n6\n"},
                                                                {"LOWER_ROW", "1\n2 4\n3 5 6\n"},
                                                                {"UPPER_DIAG_ROW", "0 1 2 3\n0 4 5\n0 6\n0\n"},
                                                                {"LOWER_DIAG_ROW", "0\n1 0\n2 4 0\n3 5 6 0\n"}};
  for (const auto& [format, weights] : others) {
    EXPECT_EQ(parse(matrix("TSP", format, "4", weights)).costs(), full.costs()) << format;
  }
  // Numbers may wrap anywhere, and a stop's cost to itself means nothing.
  EXPECT_EQ(parse(matrix("TSP", "FULL_MATRIX", "4", "9999 1 2\n3 1 9999 4 5 2\n\n4 9999 6 3 5 6 9999\n")).costs(),
            full.costs());
  for (const auto& [format, weights] : std::vector<std::pair<std::string, std::string>>{
           {"FULL_MATRIX", "-1 1 2 3\n1 -1 4 5\n2 4 -1 6\n3 5 6 -1\n"},
           {"UPPER_DIAG_ROW", "-1 1 2 3\n-1 4 5\n-1 6\n-1\n"},
           {"LOWER_DIAG_ROW", "-1\n1 -1\n2 4 -1\n3 5 6 -1\n"}}) {
    EXPECT_EQ(error_of(matrix("TSP", format, "4", weights)), "") << format;
    EXPECT_EQ(parse(matrix("TSP", format, "4", weights)).costs(), full.costs()) << format;
  }
}

TEST(Tsplib, ExplicitMapsGetPoints) {
  const GraphProblem circle = parse(matrix("TSP", "FULL_MATRIX", "4", FULL));
  for (std::size_t i = 0; i < 4; ++i) {
    const Point2 a = circle.points()[i];
    const Point2 b = circle.points()[(i + 1) % 4];
    EXPECT_NEAR(std::hypot(a.x, a.y), 1.0, 1e-12);
    EXPECT_NEAR(std::hypot(a.x - b.x, a.y - b.y), std::sqrt(2.0), 1e-12);
  }

  const std::string head = "TYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: FULL_MATRIX\n";
  const std::string weights = std::string("EDGE_WEIGHT_SECTION\n") + FULL;
  const std::string display = "DISPLAY_DATA_SECTION\n2 20 2\n1 10 1\n4 40 4\n3 30 3\n";
  for (const std::string& text : {head + weights + display, head + display + weights}) {
    const GraphProblem p = parse(text);
    EXPECT_EQ(p.cost(2, 3), 6.0);
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(p.points()[i].x, 10.0 * static_cast<double>(i + 1));
      EXPECT_EQ(p.points()[i].y, static_cast<double>(i + 1));
    }
  }
}

TEST(Tsplib, AtspKeepsDirections) {
  const std::string weights = "0 1 2\n7 0 3\n4 5 0\n";
  const GraphProblem p = parse(matrix("ATSP", "FULL_MATRIX", "3", weights));
  EXPECT_EQ(p.cost(0, 1), 1.0);
  EXPECT_EQ(p.cost(1, 0), 7.0);
  EXPECT_FALSE(p.is_symmetric());
  // The same numbers in a file that promises symmetric costs are damaged.
  EXPECT_TRUE(contains(error_of(matrix("TSP", "FULL_MATRIX", "3", weights)), "EDGE_WEIGHT_SECTION (line 6)"));
}

TEST(Tsplib, WindowsLineEndingsAndMissingEof) {
  const std::string unix_text = coordinates("EUC_2D", "3", TRIANGLE);
  std::string windows;
  for (const char c : unix_text) windows += c == '\n' ? std::string("\r\n") : std::string(1, c);
  const std::vector<double> costs = parse(unix_text).costs();
  EXPECT_EQ(parse(windows).costs(), costs);
  EXPECT_EQ(parse(windows).name(), "small");
  EXPECT_EQ(parse("\xEF\xBB\xBF" + windows).costs(), costs);                         // a byte order mark
  EXPECT_EQ(parse(unix_text.substr(0, unix_text.size() - 4)).costs(), costs);        // no EOF
  EXPECT_EQ(parse(unix_text.substr(0, unix_text.size() - 5)).costs(), costs);        // nor a last line ending
  EXPECT_EQ(parse(unix_text + "anything may follow the end\n").costs(), costs);
}

TEST(Tsplib, HeaderVariants) {
  const GraphProblem p = parse(
      "\nNAME : spaced out  \nCOMMENT : 3 stops: a, b and c\nCOMMENT: again\nTYPE : TSP (M.~Hofmeister)\n"
      "SOURCE: unknown keys are ignored\n\nEDGE_WEIGHT_TYPE:EUC_2D\n  DIMENSION\t:\t3\nEDGE_WEIGHT_FORMAT: FUNCTION\n"
      "NODE_COORD_TYPE: TWOD_COORDS\nDISPLAY_DATA_TYPE: COORD_DISPLAY\nNODE_COORD_SECTION :\n"
      " 3 1.0e+00 +1.\n\n1 0 -0.0\n2 .3e1 4.0\n EOF \n");
  EXPECT_EQ(p.name(), "spaced out");
  EXPECT_EQ(p.costs(), parse(coordinates("EUC_2D", "3", TRIANGLE)).costs());
}

TEST(Tsplib, BadFilesThrow) {
  EXPECT_THROW(parse(""), std::invalid_argument);
  EXPECT_THROW(parse("\n\n"), std::invalid_argument);
  EXPECT_THROW(parse("EOF\n"), std::invalid_argument);

  // Each error names the field and the line.
  const auto expect_error = [](const std::string& text, const std::string& where, const std::string& what) {
    const std::string error = error_of(text);
    EXPECT_TRUE(contains(error, where) && contains(error, what)) << "got: " << error << "\nwant: " << where << what;
  };
  for (const char* dimension : {"2", "0", "999999999", "5001", "99999999999999999999999999", "abc", "-3", "3.5", ""}) {
    expect_error(coordinates("EUC_2D", dimension, TRIANGLE), "DIMENSION (line 3)", dimension);
  }
  const std::string nodes = "NODE_COORD_SECTION (line ";
  expect_error(coordinates("EUC_2D", "4", TRIANGLE), nodes + "9)", "EOF");
  expect_error(coordinates("EUC_2D", "3", "1 0 0\n2 3 4\n2 1 1\n"), nodes + "8)", "twice");
  expect_error(coordinates("EUC_2D", "3", "1 0 0\n2 3 4\n4 1 1\n"), nodes + "8)", "\"4\"");
  expect_error(coordinates("EUC_2D", "3", "0 0 0\n1 3 4\n2 1 1\n"), nodes + "6)", "\"0\"");
  expect_error(coordinates("EUC_2D", "3", "1 0 0\n-2 3 4\n3 1 1\n"), nodes + "7)", "\"-2\"");
  expect_error(coordinates("EUC_2D", "3", "1 0 0\n2 3\n3 1 1\n"), nodes + "7)", "2 3");
  expect_error(coordinates("EUC_2D", "3", "1 0 0\n2 3 4 5\n3 1 1\n"), nodes + "7)", "2 3 4 5");
  for (const char* number : {"nan", "inf", "-inf", "1e999", "1e200", "0x10", "1,5", "1e", ".", "-", "4x"}) {
    expect_error(coordinates("EUC_2D", "3", "1 0 0\n2 3 " + std::string(number) + "\n3 1 1\n"), nodes + "7)", number);
  }
  expect_error(coordinates("EUC_2D", "3", std::string(TRIANGLE) + "4 1 1\n"), "line 9", "4 1 1");

  const std::string weights = "EDGE_WEIGHT_SECTION (line ";
  expect_error(matrix("TSP", "UPPER_ROW", "4", "1 2 3\n4 5\n"), weights + "9)", "5 of 6");
  expect_error("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: UPPER_ROW\n"
               "EDGE_WEIGHT_SECTION\n1 2",
               weights + "6)", "2 of 3");
  expect_error(matrix("TSP", "UPPER_ROW", "4", "1 2 3\n4 5\n6 7\n"), weights + "9)", "\"7\"");
  expect_error(matrix("TSP", "UPPER_ROW", "4", "1 2 3\n4 5\n6\n7\n"), "line 10", "\"7\"");
  for (const char* number : {"-1", "nan", "inf", "1e999", "x"}) {
    expect_error(matrix("TSP", "UPPER_ROW", "3", "1 2\n" + std::string(number) + "\n"), weights + "8)", number);
  }
  // Only the sign is free on the diagonal, and only there.
  expect_error(matrix("TSP", "FULL_MATRIX", "3", "0 1 2\n1 nan 3\n2 3 0\n"), weights + "8)", "nan");
  expect_error(matrix("TSP", "FULL_MATRIX", "3", "0 1 2\n1 0 -3\n2 -3 0\n"), weights + "8)", "-3");
  expect_error(matrix("TSP", "UPPER_DIAG_ROW", "3", "0 1 2\n0 -3\n0\n"), weights + "8)", "-3");
  expect_error(matrix("TSP", "LOWER_DIAG_ROW", "3", "0\n-1 0\n2 3 0\n"), weights + "8)", "-1");

  expect_error("DIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n1 0 0\n2 0 1\n3 1 1\n", "TYPE", "missing");
  expect_error("TYPE: TSP\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n1 0 0\n", nodes + "3)", "DIMENSION");
  expect_error("TYPE: TSP\nDIMENSION: 3\nNODE_COORD_SECTION\n1 0 0\n2 0 1\n3 1 1\n", "EDGE_WEIGHT_TYPE", "missing");
  expect_error("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n", "NODE_COORD_SECTION", "missing");
  expect_error("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: UPPER_ROW\n",
               "EDGE_WEIGHT_SECTION", "missing");
  expect_error("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_SECTION\n1 2 3\n", weights + "4)",
               "EDGE_WEIGHT_FORMAT");
  expect_error("TYPE: TSP\nDIMENSION: 3\nDIMENSION: 4000\n", "DIMENSION (line 3)", "twice");
  expect_error(coordinates("EUC_2D", "3", std::string(TRIANGLE) + "NODE_COORD_SECTION\n" + TRIANGLE), nodes + "9)",
               "twice");
  const std::string and_weights = std::string(TRIANGLE) + "EDGE_WEIGHT_FORMAT: UPPER_ROW\nEDGE_WEIGHT_SECTION\n1 2 3\n";
  expect_error(coordinates("EUC_2D", "3", and_weights), weights + "10)", "EXPLICIT");
  expect_error("TYPE: TSP\nDIMENSION: 3\nNODE_COORD_SECTION: 1 0 0\n2 3 4\n3 1 1\n", nodes + "3)", "1 0 0");
}

TEST(Tsplib, GeoRange) {
  EXPECT_EQ(error_of(coordinates("GEO", "3", "1 90 360\n2 -90 -360\n3 0 0\n")), "");
  for (const char* place : {"90.01 0", "-91 0", "0 360.01", "0 -361"}) {
    const std::string nodes = "1 0 0\n2 " + std::string(place) + "\n3 1 1\n";
    const std::string error = error_of(coordinates("GEO", "3", nodes));
    EXPECT_TRUE(contains(error, "NODE_COORD_SECTION (line 7)") && contains(error, place)) << error;
    EXPECT_EQ(error_of(coordinates("EUC_2D", "3", nodes)), "");
    // The same when the file names the distance after the coordinates.
    EXPECT_EQ(error_of("TYPE: TSP\n\nDIMENSION: 3\n\nNODE_COORD_SECTION\n" + nodes + "EDGE_WEIGHT_TYPE: GEO\n"),
              error);
  }
}

TEST(Tsplib, UnsupportedNamesWhatItIs) {
  const auto expect_unsupported = [](const std::string& text, const std::string& where, const std::string& name) {
    const std::string error = error_of(text);
    EXPECT_TRUE(contains(error, where) && contains(error, "unsupported") && contains(error, name)) << error;
  };
  expect_unsupported("NAME: x\nTYPE: CVRP\n", "TYPE (line 2)", "CVRP");
  expect_unsupported(coordinates("EUC_3D", "3", TRIANGLE), "EDGE_WEIGHT_TYPE (line 4)", "EUC_3D");
  // More words can change the meaning; only a remark in brackets is harmless.
  expect_unsupported("NAME: x\nTYPE: TSP with time windows\n", "TYPE (line 2)", "TSP with time windows");
  expect_unsupported(coordinates("EUC_2D squared", "3", TRIANGLE), "EDGE_WEIGHT_TYPE (line 4)", "EUC_2D squared");
  EXPECT_EQ(error_of(coordinates("EUC_2D (rounded)", "3", TRIANGLE)), "");
  expect_unsupported(matrix("TSP", "UPPER_ROW by column", "3", "1 2 3\n"), "EDGE_WEIGHT_FORMAT (line 5)",
                     "UPPER_ROW by column");
  EXPECT_EQ(error_of(matrix("TSP", "UPPER_ROW (by hand)", "3", "1 2 3\n")), "");
  expect_unsupported(matrix("TSP", "UPPER_COL", "4", "1 2 3 4 5 6\n"), "EDGE_WEIGHT_FORMAT (line 5)", "UPPER_COL");
  // Leaving these out would give an answer to a different question.
  for (const char* section : {"FIXED_EDGES_SECTION", "FIXED_EDGES_SECTION:", "FIXED_EDGES_SECTION: 1 2",
                              "FIXED_EDGES", "FIXED_EDGES: 1 2", "EDGE_DATA_SECTION", "DEPOT_SECTION",
                              "EDGE_DATA_FORMAT: EDGE_LIST", "CAPACITY: 5"}) {
    const std::string line(section);
    const std::string name = line.substr(0, line.find(':'));
    expect_unsupported(coordinates("EUC_2D", "3", std::string(TRIANGLE) + line + "\n"), "(line 9)", name);
  }
}

TEST(Tsplib, ErrorsQuoteLittleOfTheFile) {
  const std::string error = error_of("TYPE: \x01\xC3" + std::string(100000, 'x') + "\n");
  EXPECT_TRUE(contains(error, "TYPE (line 1)")) << error;
  EXPECT_LT(error.size(), 120u);
  for (const char c : error) EXPECT_TRUE(c >= ' ' && c <= '~');
}

TEST(Tsplib, IgnoresTheUsersLocale) {
  const std::string text = coordinates("CEIL_2D", "3", "1 0.5 0\n2 1000.5 0\n3 0.5 1.25\n");
  const std::vector<double> costs = parse(text).costs();
  EXPECT_EQ(costs[1], 1000.0);
  EXPECT_EQ(costs[2], 2.0);
  const LocaleGuard guard;
  std::locale::global(std::locale(std::locale::classic(), new CommaDecimals));
  EXPECT_EQ(parse(text).costs(), costs);
  // Only where that locale is installed.
  if (std::setlocale(LC_ALL, "de_DE.UTF-8") != nullptr) {
    EXPECT_EQ(parse(text).costs(), costs);
  }
}

TEST(Tsplib, LoadNamesThePath) {
  const std::string missing = testing::TempDir() + "ethorithm_no_such_map.tsp";
  const std::string path = testing::TempDir() + "ethorithm_tsplib_test.tsp";
  const auto error_from = [](const std::string& file) {
    try {
      tsplib::load(file);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  EXPECT_TRUE(contains(error_from(missing), missing));
  EXPECT_TRUE(contains(error_from(testing::TempDir()), testing::TempDir()));  // a folder

  std::ofstream(path) << coordinates("EUC_2D", "3", TRIANGLE);
  EXPECT_EQ(tsplib::load(path).cost(0, 1), 5.0);
  std::ofstream(path) << "TYPE: SOP\n";
  EXPECT_TRUE(contains(error_from(path), path));
  EXPECT_TRUE(contains(error_from(path), "TYPE (line 1)"));
  std::remove(path.c_str());
}

// The published optimal lengths, proven again from the original files (not in this repo: their licence is unclear).
TEST(Tsplib, KnownOptima) {
  const char* const folder = std::getenv("ETHORITHM_TSPLIB_DIR");
  if (folder == nullptr) GTEST_SKIP() << "set ETHORITHM_TSPLIB_DIR to a folder with the .tsp files";
  const std::vector<std::pair<std::string, double>> optima{
      {"burma14", 3323}, {"ulysses16", 6859}, {"att48", 10628}, {"eil51", 426}, {"berlin52", 7542}};
  for (const auto& [name, optimum] : optima) {
    SCOPED_TRACE(name);
    const GraphProblem p = tsplib::load(std::string(folder) + "/" + name + ".tsp");
    heuristics::MultiStart start(p, 1);
    start.run(64);
    exact::BranchAndBound search(p, start.best_tour());
    search.run(1000000);
    EXPECT_TRUE(search.done());
    EXPECT_EQ(search.best_length(), optimum);
  }
}
