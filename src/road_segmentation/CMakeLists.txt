cmake_minimum_required(VERSION 3.8)
project(road_segmentation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

# Install the Python node scripts
install(PROGRAMS
  scripts/road_segmentation_node.py
  scripts/mask_to_costmap_node.py
  scripts/carla_driver.py
  scripts/carla_game_driver.py
  scripts/carla_manual_test.py
  scripts/carla_final_driver.py
  scripts/carla_heading.py
  scripts/carla_compare_h.py
  scripts/realsense_publisher.py
  scripts/pwm_check.py
  scripts/pwm_dir_check.py
  scripts/rotary_encoder_driver.py
  scripts/steering_controller.py
  scripts/drive_bridge.py
  scripts/drivebywire.py
  scripts/carla_teleop.py
  DESTINATION lib/${PROJECT_NAME}
)

# Test image, launch files and model weights
install(FILES
  test_road.png
  DESTINATION share/${PROJECT_NAME}
)
install(DIRECTORY launch models
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
