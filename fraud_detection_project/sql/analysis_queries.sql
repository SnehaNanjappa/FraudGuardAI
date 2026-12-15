-- 1. Total transactions and total transaction value
SELECT COUNT(*) AS total_transactions,
       SUM(transaction_amount) AS total_value
FROM transactions;

-- 2. Transactions grouped by payment method
SELECT payment_method,
       COUNT(*) AS transaction_count,
       SUM(transaction_amount) AS total_value
FROM transactions
GROUP BY payment_method
ORDER BY transaction_count DESC;

-- 3. Labelled fraud count and fraud value (for historical analysis)
SELECT COUNT(*) AS fraud_count,
       SUM(transaction_amount) AS fraud_value
FROM transactions
WHERE is_fraud = 1;

-- 4. Accounts with repeated high-value transactions
SELECT account_id,
       COUNT(*) AS txn_count,
       SUM(transaction_amount) AS total_amount
FROM transactions
WHERE transaction_amount >= 50000
GROUP BY account_id
HAVING COUNT(*) >= 2;

-- 5. Join accounts with transaction history
SELECT a.account_id,
       a.customer_name,
       t.transaction_id,
       t.transaction_amount,
       t.transaction_time,
       t.location
FROM accounts a
JOIN transactions t ON a.account_id = t.account_id
ORDER BY t.transaction_time DESC;

-- 6. Alert queue
SELECT fa.alert_id,
       fa.alert_status,
       p.risk_score,
       t.transaction_id,
       t.transaction_amount,
       t.transaction_time
FROM fraud_alerts fa
JOIN predictions p ON fa.prediction_id = p.prediction_id
JOIN transactions t ON p.transaction_id = t.transaction_id
WHERE fa.alert_status IN ('Open', 'Under Review')
ORDER BY p.risk_score DESC;
