
import great_expectations as ge
import pandas as pd


def validate_data(df) -> tuple[bool, list[str]]:

    print("Validating data with Great Expectations...")

    validation_df = df.copy()
    validation_df["TotalCharges"] = pd.to_numeric(
        validation_df["TotalCharges"], errors="coerce"
    )

    context = ge.get_context(mode="ephemeral")
    datasource = context.data_sources.add_pandas(name="churn_validation")
    batch = datasource.read_dataframe(validation_df, asset_name="churn_data")
    validator = context.get_validator(
        batch=batch,
        create_expectation_suite_with_name="churn_validation",
    )

    print("Validating schema and required columns...")

    # Customer identifier
    validator.expect_column_to_exist("customerID")
    validator.expect_column_values_to_not_be_null("customerID")

    # Core demographic features
    validator.expect_column_to_exist("gender")
    validator.expect_column_to_exist("Partner")
    validator.expect_column_to_exist("Dependents")

    # Service features
    validator.expect_column_to_exist("PhoneService")
    validator.expect_column_to_exist("InternetService")
    validator.expect_column_to_exist("Contract")

    # Financial features
    validator.expect_column_to_exist("tenure")
    validator.expect_column_to_exist("MonthlyCharges")
    validator.expect_column_to_exist("TotalCharges")

    print("Validating business logic constraints...")

    validator.expect_column_values_to_be_in_set("gender", ["Male", "Female"])

    validator.expect_column_values_to_be_in_set("Partner", ["Yes", "No"])
    validator.expect_column_values_to_be_in_set("Dependents", ["Yes", "No"])
    validator.expect_column_values_to_be_in_set("PhoneService", ["Yes", "No"])

    validator.expect_column_values_to_be_in_set(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    validator.expect_column_values_to_be_in_set(
        "InternetService",
        ["DSL", "Fiber optic", "No"]
    )

    print("Validating numeric ranges...")

    validator.expect_column_values_to_be_between("tenure", min_value=0)
    validator.expect_column_values_to_be_between("MonthlyCharges", min_value=0)
    validator.expect_column_values_to_be_between(
        "TotalCharges", min_value=0, mostly=0.998
    )

    validator.expect_column_values_to_be_between(
        "tenure", min_value=0, max_value=120
    )

    validator.expect_column_values_to_be_between(
        "MonthlyCharges", min_value=0, max_value=200
    )

    print("Validating data consistency...")

    validator.expect_column_pair_values_a_to_be_greater_than_b(
        column_A="TotalCharges",
        column_B="MonthlyCharges",
        or_equal=True,
        mostly=0.95,
        ignore_row_if="either_value_is_missing",
    )

    print("Running complete validation...")

    validation_result = validator.validate()
    results = validation_result.to_json_dict()

    failed_expectations = []

    for r in results["results"]:
        if not r["success"]:
            expectation_type = r["expectation_config"]["type"]
            failed_expectations.append(expectation_type)

    total_checks = len(results["results"])
    passed_checks = sum(1 for r in results["results"] if r["success"])
    failed_checks = total_checks - passed_checks

    if results["success"]:
        print(
            f"Data validation passed: "
            f"{passed_checks}/{total_checks} checks successfully."
        )
    else:
        print(
            f"Data validation failed: "
            f"{passed_checks}/{total_checks} checks passed, "
            f"{failed_checks} failed."
        )
        print(f"Failed expectations: {failed_expectations}")

    return results["success"], failed_expectations
