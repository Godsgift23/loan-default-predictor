def add_features(X):
    X = X.copy()
    X["LoanToIncome"] = X["LoanAmount"] / X["Income"]
    r = X["InterestRate"] / 1200
    payment = X["LoanAmount"] * r / (1 - (1 + r) ** -X["LoanTerm"])
    X["PaymentToIncome"] = payment / (X["Income"] / 12)
    return X
