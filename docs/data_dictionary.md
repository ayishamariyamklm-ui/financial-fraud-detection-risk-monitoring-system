# 📖 Data Dictionary

## Raw Dataset Schema

| #   | Column         | Type   | Description                                 |
| --- | -------------- | ------ | ------------------------------------------- |
| 1   | step           | int    | Time (1 step = 1 hour, max 744)             |
| 2   | type           | string | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER |
| 3   | amount         | float  | Transaction amount                          |
| 4   | nameOrig       | string | Sender customer ID                          |
| 5   | oldbalanceOrg  | float  | Sender balance before                       |
| 6   | newbalanceOrig | float  | Sender balance after                        |
| 7   | nameDest       | string | Recipient ID                                |
| 8   | oldbalanceDest | float  | Recipient balance before                    |
| 9   | newbalanceDest | float  | Recipient balance after                     |
| 10  | isFraud        | int    | TARGET: 1 if fraud                          |
| 11  | isFlaggedFraud | int    | System rule flag                            |

## Class Distribution

| Class  | Count     | %      |
| ------ | --------- | ------ |
| Normal | 6,354,407 | 99.87% |
| Fraud  | 8,213     | 0.13%  |

## Key Insights

- Fraud ONLY in TRANSFER and CASH_OUT
- Fraudsters drain accounts to $0
- Amount often equals exact balance
- isFlaggedFraud catches <0.2% of fraud

## Engineered Features

- Balance change/ratio/drain
- Amount ratio, log, percentile
- Hour, day, cyclic encoding
- One-hot transaction type
- Interaction features
