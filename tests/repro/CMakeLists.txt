find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
set(test_root "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(python "${Python3_EXECUTABLE}" -B)
set(matcher $<TARGET_FILE:implicit-minimal-matcher>)

function(ims_test name)
    add_test(NAME ims-${name} COMMAND ${ARGN})
    set_tests_properties(ims-${name} PROPERTIES LABELS ims-synthetic RUN_SERIAL TRUE
        ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;OPENBLAS_NUM_THREADS=1;VECLIB_MAXIMUM_THREADS=1;OMP_NUM_THREADS=1")
endfunction()

add_executable(ims-optimizer-check "${test_root}/p0/atlas_repair/optimizer.cpp")
target_link_libraries(ims-optimizer-check PRIVATE implicit-minimal-matching)
ims_test(optimizer ims-optimizer-check "${test_root}/blender_validation/fixtures/train")
ims_test(fixes genus-validation --stage fixes)
ims_test(statistics ${python} "${test_root}/e2e/test_scientific_extensions.py")
ims_test(analysis ${python} "${test_root}/p0/analysis_repair/test_analysis.py")
ims_test(legacy ${python} "${test_root}/p0/model_guards/legacy.py")
ims_test(eligibility ${python} "${CMAKE_CURRENT_SOURCE_DIR}/probe.py" eligibility ${matcher})
if(UNIX)
    # The short-write control needs POSIX file limits.
    ims_test(publication ${python} "${CMAKE_CURRENT_SOURCE_DIR}/probe.py" publication ${matcher})
endif()
ims_test(transfer-report ${python} "${CMAKE_CURRENT_SOURCE_DIR}/transfer.py" ${matcher})
ims_test(surface-guards ${python} "${CMAKE_CURRENT_SOURCE_DIR}/surface_guards.py" ${matcher})

add_executable(ims-scale-check penalty_scale.cpp)
target_link_libraries(ims-scale-check PRIVATE implicit-minimal-matching)
ims_test(penalty-scale ims-scale-check)
