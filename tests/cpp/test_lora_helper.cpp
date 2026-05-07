// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "lora/helper.hpp"
#include "openvino/runtime/properties.hpp"

using namespace ov::genai;

TEST(LoraHelperTest, extract_adapters_removes_nested_device_properties) {
    const ov::AnyMap properties = {
        ov::device::properties("CPU", ov::genai::adapters()),
        {"KV_CACHE_PRECISION", std::string{"u8"}}
    };

    std::optional<AdapterConfig> adapter_config;
    const auto filtered_properties = extract_adapters_from_properties(properties, &adapter_config);

    ASSERT_TRUE(adapter_config.has_value());
    ASSERT_EQ(filtered_properties->count(AdaptersProperty::name()), 0);
    ASSERT_EQ(filtered_properties->count("KV_CACHE_PRECISION"), 1);
    ASSERT_EQ(filtered_properties->count(ov::device::properties.name()), 1);

    const auto device_properties = filtered_properties->at(ov::device::properties.name()).as<ov::AnyMap>();
    ASSERT_EQ(device_properties.count("CPU"), 1);

    const auto cpu_properties = device_properties.at("CPU").as<ov::AnyMap>();
    EXPECT_EQ(cpu_properties.count(AdaptersProperty::name()), 0);
}

TEST(LoraHelperTest, extract_adapters_preserves_top_level_precedence) {
    const auto top_level_config = AdapterConfig(AdapterConfig::MODE_STATIC);
    const auto nested_config = AdapterConfig(AdapterConfig::MODE_DYNAMIC);
    const ov::AnyMap properties = {
        ov::genai::adapters(top_level_config),
        ov::device::properties("CPU", ov::genai::adapters(nested_config))
    };

    std::optional<AdapterConfig> adapter_config;
    const auto filtered_properties = extract_adapters_from_properties(properties, &adapter_config);

    ASSERT_TRUE(adapter_config.has_value());
    EXPECT_EQ(adapter_config->get_mode(), AdapterConfig::MODE_STATIC);

    const auto device_properties = filtered_properties->at(ov::device::properties.name()).as<ov::AnyMap>();
    const auto cpu_properties = device_properties.at("CPU").as<ov::AnyMap>();
    EXPECT_EQ(cpu_properties.count(AdaptersProperty::name()), 0);
}
