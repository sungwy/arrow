// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "arrow/testing/gtest_util.h"
#include "arrow/util/checked_cast.h"

#include "parquet/file_reader.h"
#include "parquet/geospatial/statistics.h"
#include "parquet/metadata.h"
#include "parquet/schema.h"
#include "parquet/test_util.h"
#include "parquet/types.h"

namespace parquet::geospatial {

// GH-46266: Read the GEOMETRY/GEOGRAPHY test files from the parquet-testing
// submodule and check that the logical type, CRS, edge-interpolation algorithm,
// and GeospatialStatistics are reconstructed as expected. Expected values are
// derived from the fixtures' generators (data/geospatial/*.yaml / *-gen.py).

TEST(TestGeospatialMetadata, TestReadGeometryLogicalType) {
  // The geometry column is column 1 in the crs-*.parquet fixtures (column 0 is wkt).
  struct Case {
    std::string file;
    std::string expected_crs;
  };
  const std::vector<Case> cases = {
      {"crs-default.parquet", ""},
      {"crs-srid.parquet", "srid:5070"},
      {"crs-projjson.parquet", "projjson:projjson_epsg_5070"},
  };

  for (const auto& c : cases) {
    ARROW_SCOPED_TRACE(c.file);
    std::string path = std::string(test::get_data_dir()) + "/geospatial/" + c.file;
    auto reader = ParquetFileReader::OpenFile(path, false);
    auto logical_type = reader->metadata()->schema()->Column(1)->logical_type();
    ASSERT_TRUE(logical_type->is_geometry());
    const auto& geometry_type =
        ::arrow::internal::checked_cast<const GeometryLogicalType&>(*logical_type);
    EXPECT_EQ(geometry_type.crs(), c.expected_crs);
  }
}

TEST(TestGeospatialMetadata, TestReadGeographyLogicalType) {
  std::string path =
      std::string(test::get_data_dir()) + "/geospatial/crs-geography.parquet";
  auto reader = ParquetFileReader::OpenFile(path, false);
  auto logical_type = reader->metadata()->schema()->Column(1)->logical_type();
  ASSERT_TRUE(logical_type->is_geography());
  const auto& geography_type =
      ::arrow::internal::checked_cast<const GeographyLogicalType&>(*logical_type);
  EXPECT_EQ(geography_type.crs(), "");
  EXPECT_EQ(geography_type.algorithm(),
            LogicalType::EdgeInterpolationAlgorithm::SPHERICAL);
  EXPECT_EQ(geography_type.algorithm_name(), "spherical");
}

TEST(TestGeospatialMetadata, TestReadGeospatialStatistics) {
  std::string path = std::string(test::get_data_dir()) + "/geospatial/geospatial.parquet";
  auto reader = ParquetFileReader::OpenFile(path, false);
  auto file_metadata = reader->metadata();
  // Schema: group (0, string), wkt (1, string), geometry (2).
  ASSERT_TRUE(file_metadata->schema()->Column(2)->logical_type()->is_geometry());

  // Row group 0 ("all") contains one non-empty geometry of every geometry type
  // and dimension combination. Per data/geospatial/geospatial.yaml, Z = X + Y
  // and the bundled M values give the bounds below (XYZM order).
  auto geo_stats = file_metadata->RowGroup(0)->ColumnChunk(2)->geo_statistics();
  ASSERT_NE(geo_stats, nullptr);

  const auto lower = geo_stats->lower_bound();
  const auto upper = geo_stats->upper_bound();
  EXPECT_DOUBLE_EQ(lower[0], 10.0);    // X min
  EXPECT_DOUBLE_EQ(upper[0], 40.0);    // X max
  EXPECT_DOUBLE_EQ(lower[1], 10.0);    // Y min
  EXPECT_DOUBLE_EQ(upper[1], 40.0);    // Y max
  EXPECT_DOUBLE_EQ(lower[2], 30.0);    // Z min
  EXPECT_DOUBLE_EQ(upper[2], 80.0);    // Z max
  EXPECT_DOUBLE_EQ(lower[3], 200.0);   // M min
  EXPECT_DOUBLE_EQ(upper[3], 1600.0);  // M max

  ASSERT_TRUE(geo_stats->geometry_types().has_value());
  EXPECT_THAT(*geo_stats->geometry_types(),
              ::testing::ElementsAre(1, 2, 3, 4, 5, 6, 7,                         // XY
                                     1001, 1002, 1003, 1004, 1005, 1006, 1007,    // XYZ
                                     2001, 2002, 2003, 2004, 2005, 2006, 2007,    // XYM
                                     3001, 3002, 3003, 3004, 3005, 3006, 3007));  // XYZM
}

TEST(TestGeospatialMetadata, TestReadGeometryArbitraryCrs) {
  // crs-arbitrary-value.parquet stores an inline PROJJSON document as its CRS;
  // arbitrary CRS strings must round-trip verbatim (column 1 is the geometry).
  std::string path =
      std::string(test::get_data_dir()) + "/geospatial/crs-arbitrary-value.parquet";
  auto reader = ParquetFileReader::OpenFile(path, false);
  auto logical_type = reader->metadata()->schema()->Column(1)->logical_type();
  ASSERT_TRUE(logical_type->is_geometry());
  const auto& geometry_type =
      ::arrow::internal::checked_cast<const GeometryLogicalType&>(*logical_type);
  EXPECT_THAT(geometry_type.crs(),
              ::testing::AllOf(::testing::StartsWith("{"),
                               ::testing::HasSubstr("\"code\":5070")));
}

TEST(TestGeospatialMetadata, TestReadGeospatialStatisticsWithNaN) {
  // geospatial-with-nan.parquet contains coordinates with NaN values; NaNs are
  // skipped when computing bounds, so the resulting bounding box is finite.
  std::string path =
      std::string(test::get_data_dir()) + "/geospatial/geospatial-with-nan.parquet";
  auto reader = ParquetFileReader::OpenFile(path, false);
  auto geo_stats = reader->metadata()->RowGroup(0)->ColumnChunk(2)->geo_statistics();
  ASSERT_NE(geo_stats, nullptr);

  EXPECT_THAT(geo_stats->dimension_valid(),
              ::testing::ElementsAre(true, true, true, true));
  const auto lower = geo_stats->lower_bound();
  const auto upper = geo_stats->upper_bound();
  EXPECT_DOUBLE_EQ(lower[0], 10.0);   // X min
  EXPECT_DOUBLE_EQ(upper[0], 130.0);  // X max
  EXPECT_DOUBLE_EQ(lower[1], 20.0);   // Y min
  EXPECT_DOUBLE_EQ(upper[1], 140.0);  // Y max
  EXPECT_DOUBLE_EQ(lower[2], 30.0);   // Z min
  EXPECT_DOUBLE_EQ(upper[2], 150.0);  // Z max
  EXPECT_DOUBLE_EQ(lower[3], 40.0);   // M min
  EXPECT_DOUBLE_EQ(upper[3], 160.0);  // M max

  ASSERT_TRUE(geo_stats->geometry_types().has_value());
  EXPECT_THAT(*geo_stats->geometry_types(), ::testing::ElementsAre(3001, 3002));
}

TEST(TestGeospatialMetadata, TestReadGeospatialStatisticsEmptyAndNull) {
  std::string path = std::string(test::get_data_dir()) + "/geospatial/geospatial.parquet";
  auto reader = ParquetFileReader::OpenFile(path, false);
  auto file_metadata = reader->metadata();

  // Row group 1 holds only empty geometries: the geometry types are still known,
  // but no coordinate bounds are produced (every dimension is invalid).
  auto empty_stats = file_metadata->RowGroup(1)->ColumnChunk(2)->geo_statistics();
  ASSERT_NE(empty_stats, nullptr);
  EXPECT_THAT(empty_stats->dimension_valid(),
              ::testing::ElementsAre(false, false, false, false));
  EXPECT_TRUE(empty_stats->geometry_types().has_value());

  // Row group 2 holds only null geometries: neither bounds nor geometry types.
  auto null_stats = file_metadata->RowGroup(2)->ColumnChunk(2)->geo_statistics();
  ASSERT_NE(null_stats, nullptr);
  EXPECT_THAT(null_stats->dimension_valid(),
              ::testing::ElementsAre(false, false, false, false));
  EXPECT_FALSE(null_stats->geometry_types().has_value());
}

}  // namespace parquet::geospatial
