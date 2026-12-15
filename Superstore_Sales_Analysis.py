"""
Superstore Sales Data Analysis - assignment script.

Generated from Superstore_Sales_Analysis.ipynb: every code cell in the notebook,
in order, with the question text kept as a comment. Runs top to bottom from the
folder that contains Superstore.csv.
"""


# ========================================================================
# 0. Setup
# ========================================================================

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

print("pandas", pd.__version__, "| numpy", np.__version__, "| seaborn", sns.__version__)

# Works inside Jupyter (rich HTML tables) and also when the notebook is executed
# head-less by a plain Python runner, where IPython is not installed.
try:
    from IPython.display import display
except ImportError:                      # pragma: no cover
    def display(obj):
        print(obj)

# ========================================================================
# Section 1 — Data Understanding and Exploration
# ========================================================================

# ========================================================================
# 1.** Load the dataset using Pandas.
# ========================================================================

# %%
d = pd.read_csv("Superstore.csv", encoding="cp1252")
print("Loaded:", d.shape)
d.head()

# ========================================================================
# 2.** Display the first 10 and last 10 records.
# ========================================================================

# %%
print("--- FIRST 10 ROWS ---")
display(d.head(10))
print("--- LAST 10 ROWS ---")
display(d.tail(10))

# ========================================================================
# 3.** Display the total number of rows and columns.
# ========================================================================

# %%
print(f"Rows    : {d.shape[0]:,}")
print(f"Columns : {d.shape[1]}")

# ========================================================================
# 4.** Display all column names.
# ========================================================================

# %%
for i, col in enumerate(d.columns, 1):
    print(f"{i:2d}. {col}")

# ========================================================================
# 5.** Identify the data type of each column.
# ========================================================================

# %%
print(d.dtypes.to_string())

# ========================================================================
# 6.** Identify numerical and categorical columns.
# ========================================================================

# %%
# In pandas 3 text columns have dtype 'str' (not 'object'), so we exclude numbers
# instead of hunting for a specific dtype name.
numerical_cols = d.select_dtypes(include="number").columns.tolist()
categorical_cols = d.select_dtypes(exclude="number").columns.tolist()

print(f"NUMERICAL ({len(numerical_cols)}):")
print("  ", numerical_cols)
print()
print(f"CATEGORICAL / TEXT ({len(categorical_cols)}):")
print("  ", categorical_cols)

# ========================================================================
# 7.** Calculate the total number of missing values in each column.
# ========================================================================

# %%
missing = d.isna().sum().sort_values(ascending=False)
print("Total missing cells:", int(missing.sum()))
print()
missing.to_frame("missing_values")

# ========================================================================
# 8.** Calculate the percentage of missing values in each column.
# ========================================================================

# %%
missing_pct = (d.isna().sum() / len(d) * 100).round(4)
missing_pct = missing_pct.sort_values(ascending=False)
missing_pct.to_frame("% missing")

# ========================================================================
# 9.** Check whether the dataset contains duplicate records.
# ========================================================================

# %%
dupes = d.duplicated().sum()
print(f"Duplicate rows: {dupes}")
print(f"Percentage    : {dupes / len(d):.2%}")
print()
print("Example of a duplicated record:")
d[d.duplicated(keep=False)].sort_values("Row ID").head(4)

# ========================================================================
# 10.** Identify and remove duplicate records.
# ========================================================================

# %%
print("Before:", d.shape)
d = d.drop_duplicates().reset_index(drop=True)
print("After :", d.shape)
print("Duplicates remaining:", d.duplicated().sum())

# ========================================================================
# 11.** Generate descriptive statistics for all numerical columns.
# ========================================================================

# %%
d.describe().T

# ========================================================================
# 12.** Calculate the number of unique customers.
# ========================================================================

# %%
print("Unique Customer IDs  :", d["Customer ID"].nunique())
print("Unique Customer Names:", d["Customer Name"].nunique())

# ========================================================================
# 13.** Calculate the number of unique orders.
# ========================================================================

# %%
print("Unique Order IDs:", d["Order ID"].nunique())

# ========================================================================
# 14.** Calculate the number of unique products.
# ========================================================================

# %%
print("Unique Product IDs  :", d["Product ID"].nunique())
print("Unique Product Names:", d["Product Name"].nunique())

# ========================================================================
# 15.** Count the number of unique cities, states and countries.
# ========================================================================

# %%
d[["City", "State", "Country"]].nunique().to_frame("unique values")

# ========================================================================
# 16.** Identify all unique product categories.
# ========================================================================

# %%
print("Categories:", sorted(d["Category"].unique()))
print()
print(d["Category"].value_counts().to_string())

# ========================================================================
# 17.** Identify all unique product sub-categories.
# ========================================================================

# %%
subcats = sorted(d["Sub-Category"].unique())
print(f"{len(subcats)} sub-categories:")
for s in subcats:
    print("  -", s)

# ========================================================================
# 18.** Calculate the number of records belonging to each Segment.
# ========================================================================

# %%
seg = d["Segment"].value_counts().to_frame("records")
seg["percent %"] = (seg["records"] / len(d) * 100).round(2)
seg

# ========================================================================
# 19.** Identify the earliest and latest order dates.
# ========================================================================

# %%
d["Order Date"] = pd.to_datetime(d["Order Date"], format="%m/%d/%Y")
print("Earliest order date:", d["Order Date"].min().date())
print("Latest order date  :", d["Order Date"].max().date())
print("Period covered     :", (d["Order Date"].max() - d["Order Date"].min()).days, "days")

# ========================================================================
# 20.** Identify the earliest and latest shipping dates.
# ========================================================================

# %%
d["Ship Date"] = pd.to_datetime(d["Ship Date"], format="%m/%d/%Y")
print("Earliest ship date:", d["Ship Date"].min().date())
print("Latest ship date  :", d["Ship Date"].max().date())

# ========================================================================
# Section 2 — Sales Analysis
# ========================================================================

# ========================================================================
# 21.** Calculate the total sales generated by the company.
# ========================================================================

# %%
total_sales = d["Sales"].sum()
print(f"Total sales: ${total_sales:,.2f}")

# ========================================================================
# 22.** Calculate the average sales per transaction row.
# ========================================================================

# %%
print(f"Average sales per row: ${d['Sales'].mean():,.2f}")
print(f"Median sales per row : ${d['Sales'].median():,.2f}")
print()
print("The mean is much larger than the median -> the distribution is right-skewed,")
print("i.e. a small number of very large orders pull the average up.")

# ========================================================================
# 23.** Calculate the minimum and maximum sales.
# ========================================================================

# %%
print(f"Minimum sales: ${d['Sales'].min():,.2f}")
print(f"Maximum sales: ${d['Sales'].max():,.2f}")
print(f"Range        : ${d['Sales'].max() - d['Sales'].min():,.2f}")

# ========================================================================
# 24.** Identify the top 10 transactions with the highest sales.
# ========================================================================

# %%
d.nlargest(10, "Sales")[["Order ID", "Order Date", "Customer Name", "Product Name",
                         "Category", "Sales", "Quantity", "Discount", "Profit"]]

# ========================================================================
# 25.** Identify the bottom 10 transactions with the lowest sales.
# ========================================================================

# %%
d.nsmallest(10, "Sales")[["Order ID", "Order Date", "Customer Name", "Product Name",
                          "Category", "Sales", "Quantity", "Discount", "Profit"]]

# ========================================================================
# 26.** Calculate total sales by customer segment.
# ========================================================================

# %%
sales_by_segment = d.groupby("Segment")["Sales"].sum().sort_values(ascending=False)
sales_by_segment.to_frame("total_sales")

# ========================================================================
# 27.** Identify the segment generating the highest sales.
# ========================================================================

# %%
top_segment = d.groupby("Segment")["Sales"].sum().idxmax()
top_value = d.groupby("Segment")["Sales"].sum().max()
print(f"Highest-selling segment: {top_segment}  (${top_value:,.2f})")

# ========================================================================
# 28.** Calculate total sales by region.
# ========================================================================

# %%
sales_by_region = d.groupby("Region")["Sales"].sum().sort_values(ascending=False)
sales_by_region.to_frame("total_sales")

# ========================================================================
# 29.** Identify the region contributing the highest percentage of sales.
# ========================================================================

# %%
region_pct = (d.groupby("Region")["Sales"].sum() / d["Sales"].sum() * 100).sort_values(ascending=False)
print("Percentage of total sales by region:")
print(region_pct.round(2).to_string())
print()
print(f"Highest-contributing region: {region_pct.idxmax()} ({region_pct.max():.2f}%)")

# ========================================================================
# 30.** Calculate total sales by state.
# ========================================================================

# %%
sales_by_state = d.groupby("State")["Sales"].sum().sort_values(ascending=False)
print(f"{len(sales_by_state)} states")
sales_by_state.head(15).to_frame("total_sales")

# ========================================================================
# 31.** Identify the top 10 states based on sales.
# ========================================================================

# %%
d.groupby("State")["Sales"].sum().nlargest(10).to_frame("total_sales")

# ========================================================================
# 32.** Identify the bottom 10 states based on sales.
# ========================================================================

# %%
d.groupby("State")["Sales"].sum().nsmallest(10).to_frame("total_sales")

# ========================================================================
# 33.** Calculate total sales by city.
# ========================================================================

# %%
sales_by_city = d.groupby("City")["Sales"].sum().sort_values(ascending=False)
print(f"{len(sales_by_city)} cities")
sales_by_city.head(15).to_frame("total_sales")

# ========================================================================
# 34.** Identify the top 10 cities generating the highest sales.
# ========================================================================

# %%
d.groupby("City")["Sales"].sum().nlargest(10).to_frame("total_sales")

# ========================================================================
# 35.** Calculate total sales by shipping mode.
# ========================================================================

# %%
sales_by_ship = d.groupby("Ship Mode")["Sales"].sum().sort_values(ascending=False)
sales_by_ship.to_frame("total_sales")

# ========================================================================
# 36.** Calculate the percentage contribution of each shipping mode to overall sales.
# ========================================================================

# %%
ship_pct = (d.groupby("Ship Mode")["Sales"].sum() / d["Sales"].sum() * 100).sort_values(ascending=False)
ship_pct.round(2).to_frame("% of total sales")

# ========================================================================
# 37.** Calculate the average sales per order.
# ========================================================================

# %%
order_sales = d.groupby("Order ID")["Sales"].sum()
print(f"Average sales per order: ${order_sales.mean():,.2f}")
print(f"Median sales per order : ${order_sales.median():,.2f}")
print(f"Orders                 : {len(order_sales):,}")

# ========================================================================
# 38.** Calculate the average sales per customer.
# ========================================================================

# %%
cust_sales = d.groupby("Customer ID")["Sales"].sum()
print(f"Average sales per customer: ${cust_sales.mean():,.2f}")
print(f"Median sales per customer : ${cust_sales.median():,.2f}")
print(f"Customers                 : {len(cust_sales):,}")

# ========================================================================
# 39.** Calculate total sales by country.
# ========================================================================

# %%
d.groupby("Country")["Sales"].sum().to_frame("total_sales")

# ========================================================================
# 40.** Visualize sales distribution using an appropriate chart.
# ========================================================================

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

# A histogram on raw sales is unreadable because of the long right tail,
# so the log scale is used to show the shape properly.
sns.histplot(np.log1p(d["Sales"]), bins=60, ax=axes[0], color="#4c72b0")
axes[0].set_title("Distribution of sales (log scale)")
axes[0].set_xlabel("log(1 + Sales)")
axes[0].set_ylabel("number of order lines")

sns.boxplot(x=d["Sales"], ax=axes[1], color="#55a868")
axes[1].set_title("Box plot of sales – outliers visible")
axes[1].set_xlabel("Sales ($)")

plt.tight_layout()
plt.show()

print("Skewness of Sales:", round(d["Sales"].skew(), 2))
print("Rows above $1,000:", int((d["Sales"] > 1000).sum()),
      f"({(d['Sales'] > 1000).mean():.1%} of all rows)")

# ========================================================================
# Section 3 — Profitability Analysis
# ========================================================================

# ========================================================================
# 41.** Calculate the total profit generated by the company.
# ========================================================================

# %%
total_profit = d["Profit"].sum()
print(f"Total profit: ${total_profit:,.2f}")

# ========================================================================
# 42.** Calculate average profit per transaction row.
# ========================================================================

# %%
print(f"Average profit per row : ${d['Profit'].mean():,.2f}")
print(f"Median profit per row  : ${d['Profit'].median():,.2f}")
print(f"Rows making a loss     : {(d['Profit'] < 0).sum():,} ({(d['Profit'] < 0).mean():.1%})")

# ========================================================================
# 43.** Identify the transaction with the highest profit.
# ========================================================================

# %%
d.loc[[d["Profit"].idxmax()], ["Order ID", "Customer Name", "Product Name",
                               "Category", "Sales", "Discount", "Profit"]]

# ========================================================================
# 44.** Identify the transaction with the lowest profit.
# ========================================================================

# %%
d.loc[[d["Profit"].idxmin()], ["Order ID", "Customer Name", "Product Name",
                               "Category", "Sales", "Discount", "Profit"]]

# ========================================================================
# 45.** Identify the top 10 most profitable transactions.
# ========================================================================

# %%
d.nlargest(10, "Profit")[["Order ID", "Customer Name", "Product Name", "Category",
                          "Sales", "Discount", "Profit"]]

# ========================================================================
# 46.** Identify the 10 transactions generating the highest losses.
# ========================================================================

# %%
d.nsmallest(10, "Profit")[["Order ID", "Customer Name", "Product Name", "Category",
                           "Sales", "Discount", "Profit"]]

# ========================================================================
# 47.** Calculate total profit by region.
# ========================================================================

# %%
profit_by_region = d.groupby("Region")["Profit"].sum().sort_values(ascending=False)
profit_by_region.to_frame("total_profit")

# ========================================================================
# 48.** Identify the most profitable region.
# ========================================================================

# %%
best_region = d.groupby("Region")["Profit"].sum().idxmax()
print(f"Most profitable region: {best_region} "
      f"(${d.groupby('Region')['Profit'].sum().max():,.2f})")

# ========================================================================
# 49.** Identify the least profitable region.
# ========================================================================

# %%
worst_region = d.groupby("Region")["Profit"].sum().idxmin()
print(f"Least profitable region: {worst_region} "
      f"(${d.groupby('Region')['Profit'].sum().min():,.2f})")

# ========================================================================
# 50.** Calculate total profit by state.
# ========================================================================

# %%
profit_by_state = d.groupby("State")["Profit"].sum().sort_values(ascending=False)
print(f"States in profit : {(profit_by_state > 0).sum()}")
print(f"States in loss   : {(profit_by_state < 0).sum()}")
profit_by_state.head(12).to_frame("total_profit")

# ========================================================================
# 51.** Identify the top 10 most profitable states.
# ========================================================================

# %%
d.groupby("State")["Profit"].sum().nlargest(10).to_frame("total_profit")

# ========================================================================
# 52.** Identify the bottom 10 states based on profit.
# ========================================================================

# %%
d.groupby("State")["Profit"].sum().nsmallest(10).to_frame("total_profit")

# ========================================================================
# 53.** Calculate total profit by city.
# ========================================================================

# %%
profit_by_city = d.groupby("City")["Profit"].sum().sort_values(ascending=False)
print(f"Cities in profit: {(profit_by_city > 0).sum()} | cities in loss: {(profit_by_city < 0).sum()}")
profit_by_city.head(12).to_frame("total_profit")

# ========================================================================
# 54.** Identify cities where the company is operating at a loss.
# ========================================================================

# %%
loss_cities = d.groupby("City")["Profit"].sum()
loss_cities = loss_cities[loss_cities < 0].sort_values()
print(f"{len(loss_cities)} cities operate at a loss")
loss_cities.head(15).to_frame("total_profit")

# ========================================================================
# 55.** Calculate profit by customer segment.
# ========================================================================

# %%
profit_by_segment = d.groupby("Segment")["Profit"].sum().sort_values(ascending=False)
profit_by_segment.to_frame("total_profit")

# ========================================================================
# 56.** Identify the most profitable customer segment.
# ========================================================================

# %%
print(f"Most profitable segment: {d.groupby('Segment')['Profit'].sum().idxmax()}")
d.groupby("Segment")["Profit"].sum().sort_values(ascending=False).to_frame("total_profit")

# ========================================================================
# 57.** Calculate profit by shipping mode.
# ========================================================================

# %%
profit_by_ship = d.groupby("Ship Mode")["Profit"].sum().sort_values(ascending=False)
profit_by_ship.to_frame("total_profit")

# ========================================================================
# 58.** Calculate the company's overall profit margin.
# ========================================================================

# %%
overall_margin = d["Profit"].sum() / d["Sales"].sum() * 100
print(f"Overall profit margin: {overall_margin:.2f}%")
print()
print("Management's target is a net profit above 10% of sales.")
print(f"Verdict: the company is {'BELOW' if overall_margin < 10 else 'ABOVE'} target "
      f"by {abs(overall_margin - 10):.2f} percentage points.")

# ========================================================================
# 59.** Calculate profit margin for each transaction.
# ========================================================================

# %%
# Guard against division by zero with np.where
d["Profit Margin %"] = np.where(d["Sales"] > 0,
                                d["Profit"] / d["Sales"] * 100,
                                np.nan)

d[["Order ID", "Product Name", "Sales", "Profit", "Profit Margin %"]].head(10)

# ========================================================================
# 60.** Identify transactions with negative profit margins.
# ========================================================================

# %%
neg_margin = d[d["Profit Margin %"] < 0]
print(f"{len(neg_margin):,} transactions have a negative margin "
      f"({len(neg_margin) / len(d):.1%} of all rows)")
print(f"Combined loss on those rows: ${neg_margin['Profit'].sum():,.2f}")
neg_margin.nsmallest(10, "Profit Margin %")[["Order ID", "Product Name", "Category",
                                             "Sales", "Discount", "Profit", "Profit Margin %"]]

# ========================================================================
# Section 4 — Product-Wise Sales and Profit Analysis
# ========================================================================

# ========================================================================
# 61.** Calculate total sales for each individual product.
# ========================================================================

# %%
product_sales = d.groupby("Product ID")["Sales"].sum().sort_values(ascending=False)
print(f"{len(product_sales):,} unique products")
product_sales.head(10).to_frame("total_sales")

# ========================================================================
# 62.** Calculate total profit for each individual product.
# ========================================================================

# %%
product_profit = d.groupby("Product ID")["Profit"].sum().sort_values(ascending=False)
print(f"Products in profit: {(product_profit > 0).sum()} | in loss: {(product_profit < 0).sum()}")
product_profit.head(10).to_frame("total_profit")

# ========================================================================
# 63.** Calculate total quantity sold for each product.
# ========================================================================

# %%
product_qty = d.groupby("Product ID")["Quantity"].sum().sort_values(ascending=False)
product_qty.head(10).to_frame("units_sold")

# ========================================================================
# 64.** Identify the top 10 products by total sales.
# ========================================================================

# %%
top_products_sales = d.groupby(["Product ID", "Product Name"])["Sales"].sum()                       .nlargest(10).reset_index()
top_products_sales

# ========================================================================
# 65.** Identify the bottom 10 products by total sales.
# ========================================================================

# %%
d.groupby(["Product ID", "Product Name"])["Sales"].sum().nsmallest(10).reset_index()

# ========================================================================
# 66.** Identify the top 10 products by total profit.
# ========================================================================

# %%
top_products_profit = d.groupby(["Product ID", "Product Name"])["Profit"].sum()                        .nlargest(10).reset_index()
top_products_profit

# ========================================================================
# 67.** Identify the bottom 10 products by total profit.
# ========================================================================

# %%
d.groupby(["Product ID", "Product Name"])["Profit"].sum().nsmallest(10).reset_index()

# ========================================================================
# 68.** Identify products generating negative total profit.
# ========================================================================

# %%
prod = d.groupby(["Product ID", "Product Name"]).agg(
    sales=("Sales", "sum"), profit=("Profit", "sum"), qty=("Quantity", "sum"),
    Category=("Category", "first"))
loss_products = prod[prod["profit"] < 0].sort_values("profit")
print(f"{len(loss_products)} of {len(prod)} products lose money in total")
print(f"Combined loss: ${loss_products['profit'].sum():,.2f}")
loss_products.head(12)

# ========================================================================
# 69.** Identify products with high sales but low profit.
# ========================================================================

# %%
# Define "high sales" as above the 75th percentile, "low profit" as a margin under 5%
q75_sales = prod["sales"].quantile(0.75)
prod["margin_%"] = prod["profit"] / prod["sales"] * 100

high_sales_low_profit = prod[(prod["sales"] > q75_sales) & (prod["margin_%"] < 5)]     .sort_values("sales", ascending=False)
print(f"'High sales / low profit' threshold: sales > ${q75_sales:,.0f} and margin < 5%")
print(f"Products matching: {len(high_sales_low_profit)}")
high_sales_low_profit.head(12)

# ========================================================================
# 70.** Identify products with low sales but high profit.
# ========================================================================

# %%
q25_sales = prod["sales"].quantile(0.25)
low_sales_high_profit = prod[(prod["sales"] < q25_sales) & (prod["margin_%"] > 30)]     .sort_values("margin_%", ascending=False)
print(f"Products matching (sales < ${q25_sales:,.0f} and margin > 30%): {len(low_sales_high_profit)}")
low_sales_high_profit.head(12)

# ========================================================================
# 71.** Calculate the average selling value per unit for each product.
# ========================================================================

# %%
unit_price = (d.groupby("Product ID")["Sales"].sum() /
              d.groupby("Product ID")["Quantity"].sum()).sort_values(ascending=False)
unit_price.head(10).to_frame("avg_unit_price")

# ========================================================================
# 72.** Calculate profit per unit sold for each product.
# ========================================================================

# %%
profit_per_unit = (d.groupby("Product ID")["Profit"].sum() /
                   d.groupby("Product ID")["Quantity"].sum()).sort_values(ascending=False)
print("Most profitable per unit:")
print(profit_per_unit.head(8).round(2).to_string())
print()
print("Least profitable per unit:")
print(profit_per_unit.tail(8).round(2).to_string())

# ========================================================================
# 73.** Identify the most frequently purchased products.
# ========================================================================

# %%
# Frequency = number of separate order lines containing the product
freq = d.groupby(["Product ID", "Product Name"])["Order ID"].nunique().sort_values(ascending=False)
print("Most frequently ordered products (distinct orders):")
freq.head(10).reset_index(name="orders")

# ========================================================================
# 74.** Identify products that have never generated a positive profit.
# ========================================================================

# %%
never_profitable = prod[prod["profit"] <= 0]
print(f"{len(never_profitable)} products have never made a positive total profit")
never_profitable.sort_values("profit").head(12)

# ========================================================================
# 75.** Compare product sales and profit using a scatter plot.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
sc = ax.scatter(prod["sales"], prod["profit"], s=16, alpha=0.55,
                c=prod["margin_%"], cmap="RdYlGn", vmin=-50, vmax=50)
ax.axhline(0, color="black", lw=0.9)
ax.set_xlabel("Total sales per product ($)")
ax.set_ylabel("Total profit per product ($)")
ax.set_title("Product sales vs profit (colour = profit margin %)")
plt.colorbar(sc, label="margin %")
plt.tight_layout()
plt.show()

print("Correlation between product sales and profit: {:.3f}".format(
    prod["sales"].corr(prod["profit"])))
print("Products with sales > $5,000 but negative profit:",
      int(((prod["sales"] > 5000) & (prod["profit"] < 0)).sum()))

# ========================================================================
# 76.** Find products that contribute to the top 20% of total sales.
# ========================================================================

# %%
# Rank products by sales, then find how few products make up 80% of total sales
prod_sorted = prod.sort_values("sales", ascending=False).copy()
prod_sorted["cum_sales_%"] = prod_sorted["sales"].cumsum() / prod_sorted["sales"].sum() * 100

top20_count = int(len(prod_sorted) * 0.20)
top20_share = prod_sorted["cum_sales_%"].iloc[top20_count - 1]

print(f"Top 20% of products = {top20_count:,} products")
print(f"They generate {top20_share:.1f}% of total sales")
print()
prod_sorted.head(10)[["sales", "cum_sales_%"]]

# ========================================================================
# 77.** Calculate the percentage contribution of each product to overall sales.
# ========================================================================

# %%
prod["sales_share_%"] = (prod["sales"] / prod["sales"].sum() * 100).round(4)
print(f"Top 10 products account for {prod['sales_share_%'].nlargest(10).sum():.1f}% of sales")
prod.sort_values("sales", ascending=False).head(10)[["sales", "sales_share_%"]]

# ========================================================================
# 78.** Calculate the percentage contribution of each product to overall profit.
# ========================================================================

# %%
prod["profit_share_%"] = (prod["profit"] / prod["profit"].sum() * 100).round(4)
print(f"Top 10 products account for {prod['profit_share_%'].nlargest(10).sum():.1f}% of profit")
prod.sort_values("profit", ascending=False).head(10)[["profit", "profit_share_%"]]

# ========================================================================
# 79.** Rank all products based on sales.
# ========================================================================

# %%
prod["sales_rank"] = prod["sales"].rank(ascending=False, method="min").astype(int)
prod.sort_values("sales_rank").head(10)[["sales", "sales_rank"]]

# ========================================================================
# 80.** Rank all products based on profitability.
# ========================================================================

# %%
prod["profit_rank"] = prod["profit"].rank(ascending=False, method="min").astype(int)
prod.sort_values("profit_rank").head(10)[["profit", "profit_rank"]]

# ========================================================================
# Section 5 — Category and Sub-Category Analysis
# ========================================================================

# ========================================================================
# 81.** Calculate total sales for each product category.
# ========================================================================

# %%
d.groupby("Category")["Sales"].sum().sort_values(ascending=False).to_frame("total_sales")

# ========================================================================
# 82.** Calculate total profit for each product category.
# ========================================================================

# %%
d.groupby("Category")["Profit"].sum().sort_values(ascending=False).to_frame("total_profit")

# ========================================================================
# 83.** Calculate total quantity sold for each category.
# ========================================================================

# %%
d.groupby("Category")["Quantity"].sum().sort_values(ascending=False).to_frame("units_sold")

# ========================================================================
# 84.** Calculate average sales for each category.
# ========================================================================

# %%
d.groupby("Category")["Sales"].agg(["mean", "median", "count"]).round(2)

# ========================================================================
# 85.** Calculate profit margin for each category.
# ========================================================================

# %%
cat = d.groupby("Category").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
cat["margin_%"] = (cat["profit"] / cat["sales"] * 100).round(2)
cat.sort_values("margin_%", ascending=False)

# ========================================================================
# 86.** Identify the category generating the highest sales.
# ========================================================================

# %%
print(f"Highest sales category: {d.groupby('Category')['Sales'].sum().idxmax()}")

# ========================================================================
# 87.** Identify the category generating the highest profit.
# ========================================================================

# %%
print(f"Highest profit category: {d.groupby('Category')['Profit'].sum().idxmax()}")

# ========================================================================
# 88.** Identify the category with the lowest profit margin.
# ========================================================================

# %%
m = (d.groupby("Category")["Profit"].sum() / d.groupby("Category")["Sales"].sum() * 100)
print(f"Lowest margin category: {m.idxmin()} ({m.min():.2f}%)")
m.round(2).to_frame("margin_%")

# ========================================================================
# 89.** Calculate sales for each sub-category.
# ========================================================================

# %%
d.groupby("Sub-Category")["Sales"].sum().sort_values(ascending=False).to_frame("total_sales")

# ========================================================================
# 90.** Calculate profit for each sub-category.
# ========================================================================

# %%
d.groupby("Sub-Category")["Profit"].sum().sort_values(ascending=False).to_frame("total_profit")

# ========================================================================
# 91.** Identify the top five sub-categories by sales.
# ========================================================================

# %%
d.groupby("Sub-Category")["Sales"].sum().nlargest(5).to_frame("total_sales")

# ========================================================================
# 92.** Identify the top five sub-categories by profit.
# ========================================================================

# %%
d.groupby("Sub-Category")["Profit"].sum().nlargest(5).to_frame("total_profit")

# ========================================================================
# 93.** Identify the bottom five sub-categories by profit.
# ========================================================================

# %%
d.groupby("Sub-Category")["Profit"].sum().nsmallest(5).to_frame("total_profit")

# ========================================================================
# 94.** Identify sub-categories generating negative profits.
# ========================================================================

# %%
sub = d.groupby("Sub-Category").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
sub["margin_%"] = (sub["profit"] / sub["sales"] * 100).round(2)
negative = sub[sub["profit"] < 0].sort_values("profit")
print(f"{len(negative)} sub-categories are loss-making:")
negative

# ========================================================================
# 95.** Compare Furniture, Office Supplies and Technology in terms of sales and profit.
# ========================================================================

# %%
comp = d.groupby("Category").agg(
    orders=("Order ID", "nunique"),
    units=("Quantity", "sum"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum"),
    avg_discount=("Discount", "mean"))
comp["margin_%"] = (comp["profit"] / comp["sales"] * 100).round(2)
comp["avg_discount_%"] = (comp["avg_discount"] * 100).round(2)
comp.drop(columns="avg_discount").sort_values("sales", ascending=False)

# ========================================================================
# 96.** Create a category-wise sales and profit comparison chart.
# ========================================================================

# %%
cat = d.groupby("Category")[["Sales", "Profit"]].sum()

x = np.arange(len(cat))
w = 0.38
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.bar(x - w/2, cat["Sales"], w, label="Sales", color="#4c72b0")
ax.bar(x + w/2, cat["Profit"], w, label="Profit", color="#c44e52")
ax.set_xticks(x)
ax.set_xticklabels(cat.index)
ax.set_title("Sales vs profit by category")
ax.set_ylabel("$")
ax.legend()
for i, (s, p) in enumerate(zip(cat["Sales"], cat["Profit"])):
    ax.text(i - w/2, s, f"${s/1000:.0f}k", ha="center", va="bottom", fontsize=8)
    ax.text(i + w/2, p, f"${p/1000:.0f}k", ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.show()

# ========================================================================
# 97.** Create a sub-category-wise profitability chart.
# ========================================================================

# %%
sub = d.groupby("Sub-Category")["Profit"].sum().sort_values()
colors = ["#c44e52" if v < 0 else "#55a868" for v in sub]

fig, ax = plt.subplots(figsize=(10, 6.5))
ax.barh(sub.index, sub.values, color=colors)
ax.axvline(0, color="black", lw=0.9)
ax.set_title("Total profit by sub-category (red = loss-making)")
ax.set_xlabel("Profit ($)")
plt.tight_layout()
plt.show()

# ========================================================================
# 98.** Identify sub-categories with high sales but negative profit.
# ========================================================================

# %%
sub_all = d.groupby("Sub-Category").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
threshold = sub_all["sales"].median()
bad = sub_all[(sub_all["sales"] > threshold) & (sub_all["profit"] < 0)].sort_values("sales", ascending=False)
print(f"Sales median = ${threshold:,.0f}")
print(f"Sub-categories with above-median sales but negative profit: {len(bad)}")
bad

# ========================================================================
# 99.** Calculate each sub-category's contribution to its parent category's sales.
# ========================================================================

# %%
cat_sub = d.groupby(["Category", "Sub-Category"])["Sales"].sum().reset_index()
cat_total = d.groupby("Category")["Sales"].sum()

cat_sub["category_total"] = cat_sub["Category"].map(cat_total)
cat_sub["share_of_category_%"] = (cat_sub["Sales"] / cat_sub["category_total"] * 100).round(2)

cat_sub.sort_values(["Category", "share_of_category_%"], ascending=[True, False])

# ========================================================================
# 100.** Determine which category should receive more business investment based on sales and profitability.
# ========================================================================

# %%
invest = d.groupby("Category").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
invest["margin_%"] = (invest["profit"] / invest["sales"] * 100).round(2)
invest["profit_per_order"] = (invest["profit"] /
                              d.groupby("Category")["Order ID"].nunique()).round(2)
invest["score"] = (invest["margin_%"].rank() + invest["profit_per_order"].rank()).round(1)
invest.sort_values("score", ascending=False)

# ========================================================================
# Section 6 — Discount Analysis
# ========================================================================

# ========================================================================
# 101.** Calculate the total number of transactions where a discount was applied.
# ========================================================================

# %%
discounted = d[d["Discount"] > 0]
print(f"Discounted transactions: {len(discounted):,} ({len(discounted)/len(d):.1%})")
print(f"Full-price transactions: {(d['Discount'] == 0).sum():,}")

# ========================================================================
# 102.** Identify all unique discount percentages.
# ========================================================================

# %%
discounts = sorted(d["Discount"].unique())
print(f"{len(discounts)} distinct discount levels:")
print([f"{x:.0%}" for x in discounts])

# ========================================================================
# 103.** Calculate the average discount offered by the company.
# ========================================================================

# %%
print(f"Average discount (all rows)       : {d['Discount'].mean():.2%}")
print(f"Average discount (discounted rows): {d.loc[d['Discount'] > 0, 'Discount'].mean():.2%}")
print(f"Maximum discount                  : {d['Discount'].max():.0%}")

# ========================================================================
# 104.** Calculate total sales for each discount level.
# ========================================================================

# %%
by_disc = d.groupby("Discount").agg(
    orders=("Order ID", "nunique"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum"))
by_disc["discount_%"] = (by_disc.index * 100).round(0)
by_disc = by_disc.set_index("discount_%")
by_disc

# ========================================================================
# 105.** Calculate total profit for each discount level.
# ========================================================================

# %%
d.groupby("Discount")["Profit"].sum().to_frame("total_profit").rename_axis("discount")

# ========================================================================
# 106.** Calculate average profit at each discount level.
# ========================================================================

# %%
avg = d.groupby("Discount").agg(
    avg_profit=("Profit", "mean"),
    avg_margin=("Profit Margin %", "mean"),
    rows=("Profit", "size")).round(2)
avg.rename_axis("discount")

# ========================================================================
# 107.** Compare profit margins for discounted and non-discounted transactions.
# ========================================================================

# %%
grp = d.assign(discounted=np.where(d["Discount"] > 0, "Discounted", "Full price"))
cmp = grp.groupby("discounted").agg(
    rows=("Profit", "size"),
    total_sales=("Sales", "sum"),
    total_profit=("Profit", "sum"),
    avg_margin=("Profit Margin %", "mean")).round(2)
cmp["realised_margin_%"] = (cmp["total_profit"] / cmp["total_sales"] * 100).round(2)
cmp

# ========================================================================
# 108.** Identify transactions where a discount resulted in negative profit.
# ========================================================================

# %%
neg_disc = d[(d["Discount"] > 0) & (d["Profit"] < 0)]
print(f"{len(neg_disc):,} discounted transactions lost money "
      f"({len(neg_disc)/max(len(d[d['Discount']>0]),1):.1%} of discounted rows)")
print(f"Total loss: ${neg_disc['Profit'].sum():,.2f}")
print()
print("Share of rows that lose money, by discount level:")
loss_rate = d.groupby("Discount").apply(
    lambda g: (g["Profit"] < 0).mean() * 100, include_groups=False).round(1)
loss_rate.to_frame("loss_rate_%")

# ========================================================================
# 109.** Find products where higher discounts are associated with losses.
# ========================================================================

# %%
# For each product, compare the average profit with no discount vs with a discount
pd_prod = d.copy()
pd_prod["bucket"] = np.where(pd_prod["Discount"] == 0, "no_discount",
                             np.where(pd_prod["Discount"] <= 0.2, "low_discount", "high_discount"))

pivot = pd_prod.pivot_table(index="Product ID", columns="bucket",
                            values="Profit", aggfunc="mean")
pivot = pivot.dropna(subset=["no_discount", "high_discount"])
pivot["profit_drop"] = (pivot["high_discount"] - pivot["no_discount"]).round(2)

worst = pivot.sort_values("profit_drop").head(12)
print("Products where heavy discounting destroys the most profit:")
worst

# ========================================================================
# 110.** Calculate the relationship between discount and profit.
# ========================================================================

# %%
print("Correlation Discount vs Profit        : {:.3f}".format(
    d["Discount"].corr(d["Profit"])))
print("Correlation Discount vs Profit Margin : {:.3f}".format(
    d["Discount"].corr(d["Profit Margin %"])))
print()
print("Average profit by discount band:")
bands = pd.cut(d["Discount"], bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.5, 0.9],
               labels=["0%", "1-10%", "11-20%", "21-30%", "31-50%", "51%+"])
d.groupby(bands, observed=True)["Profit"].agg(["count", "mean", "sum"]).round(2)

# ========================================================================
# 111.** Create a scatter plot showing Discount versus Profit.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(d["Discount"] * 100, d["Profit"], s=8, alpha=0.35, color="#4c72b0")
ax.axhline(0, color="crimson", lw=1.2, ls="--")
ax.set_xlabel("Discount (%)")
ax.set_ylabel("Profit ($)")
ax.set_title("Discount vs Profit – every order line")
ax.set_ylim(-2000, 2000)
plt.tight_layout()
plt.show()

print("The downward slope is unmistakable: as the discount grows, profit collapses")
print("through zero and keeps falling.")

# ========================================================================
# 112.** Identify the discount percentage associated with the highest average profit.
# ========================================================================

# %%
avg_profit = d.groupby("Discount")["Profit"].mean().sort_values(ascending=False)
best = avg_profit.index[0]
print(f"Highest average profit at discount = {best:.0%} "
      f"(${avg_profit.iloc[0]:,.2f} per row)")
print()
avg_profit.round(2).to_frame("avg_profit")

# ========================================================================
# 113.** Identify categories where discounts have the greatest negative impact on profit.
# ========================================================================

# %%
impact = d.groupby("Category").apply(
    lambda g: pd.Series({
        "avg_discount_%": g["Discount"].mean() * 100,
        "corr_discount_profit": g["Discount"].corr(g["Profit"]),
        "profit_at_0_%": g.loc[g["Discount"] == 0, "Profit"].mean(),
        "profit_at_30_%+": g.loc[g["Discount"] >= 0.3, "Profit"].mean(),
    }), include_groups=False).round(2)
impact["drop_per_row"] = (impact["profit_at_30_%+"] - impact["profit_at_0_%"]).round(2)
impact.sort_values("drop_per_row")

# ========================================================================
# 114.** Identify sub-categories where discounts are associated with increased sales but reduced profit.
# ========================================================================

# %%
sub_disc = d.groupby(["Sub-Category", "Discount"]).agg(
    avg_sales=("Sales", "mean"), avg_profit=("Profit", "mean")).reset_index()

rows = []
for sc, g in sub_disc.groupby("Sub-Category"):
    g = g.sort_values("Discount")
    if len(g) < 3:
        continue
    rows.append({
        "Sub-Category": sc,
        "corr_discount_sales": g["Discount"].corr(g["avg_sales"]),
        "corr_discount_profit": g["Discount"].corr(g["avg_profit"]),
    })

res = pd.DataFrame(rows).set_index("Sub-Category").round(2)
pattern = res[(res["corr_discount_sales"] > 0) & (res["corr_discount_profit"] < 0)]
print("Sub-categories where discounting raises sales but lowers profit:")
pattern.sort_values("corr_discount_profit")

# ========================================================================
# 115.** Recommend an appropriate discount strategy based on the findings.
# ========================================================================

# %%
summary = d.groupby("Discount").agg(
    rows=("Profit", "size"),
    total_profit=("Profit", "sum"),
    avg_margin=("Profit Margin %", "mean")).round(2)
summary["loss_rate_%"] = d.groupby("Discount").apply(
    lambda g: (g["Profit"] < 0).mean() * 100, include_groups=False).round(1)
summary

# ========================================================================
# Section 7 — Customer Analysis
# ========================================================================

# ========================================================================
# 116.** Calculate total sales generated by each customer.
# ========================================================================

# %%
cust = d.groupby(["Customer ID", "Customer Name"]).agg(
    orders=("Order ID", "nunique"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum")).sort_values("sales", ascending=False)
print(f"{len(cust):,} customers")
cust.head(10)

# ========================================================================
# 117.** Calculate total profit generated by each customer.
# ========================================================================

# %%
cust.sort_values("profit", ascending=False).head(10)

# ========================================================================
# 118.** Calculate the total number of orders placed by each customer.
# ========================================================================

# %%
orders_per_customer = d.groupby(["Customer ID", "Customer Name"])["Order ID"].nunique()
print("Distribution of orders per customer:")
print(orders_per_customer.describe().round(2).to_string())
print()
orders_per_customer.sort_values(ascending=False).head(10).to_frame("orders")

# ========================================================================
# 119.** Identify the top 10 customers based on sales.
# ========================================================================

# %%
cust["sales_rank"] = cust["sales"].rank(ascending=False, method="min").astype(int)
cust.nsmallest(10, "sales_rank")[["orders", "sales", "profit", "sales_rank"]]

# ========================================================================
# 120.** Identify the top 10 customers based on profit.
# ========================================================================

# %%
cust.nlargest(10, "profit")[["orders", "sales", "profit"]]

# ========================================================================
# 121.** Identify the bottom 10 customers based on profit.
# ========================================================================

# %%
cust.nsmallest(10, "profit")[["orders", "sales", "profit"]]

# ========================================================================
# 122.** Identify customers who generated losses for the company.
# ========================================================================

# %%
loss_customers = cust[cust["profit"] < 0].sort_values("profit")
print(f"{len(loss_customers)} of {len(cust)} customers have lost the company money in total")
print(f"Combined loss: ${loss_customers['profit'].sum():,.2f}")
loss_customers.head(12)

# ========================================================================
# 123.** Calculate average order value for each customer.
# ========================================================================

# %%
aov = (d.groupby(["Customer ID", "Customer Name"])["Sales"].sum() /
       d.groupby(["Customer ID", "Customer Name"])["Order ID"].nunique())
aov = aov.sort_values(ascending=False)
print(f"Average order value across all customers: ${aov.mean():,.2f}")
aov.head(10).to_frame("avg_order_value")

# ========================================================================
# 124.** Identify customers with the highest average order value.
# ========================================================================

# %%
aov.nlargest(10).to_frame("avg_order_value")

# ========================================================================
# 125.** Calculate the number of unique products purchased by each customer.
# ========================================================================

# %%
prods_per_cust = d.groupby(["Customer ID", "Customer Name"])["Product ID"].nunique()
print("Products purchased per customer:")
print(prods_per_cust.describe().round(2).to_string())
prods_per_cust.sort_values(ascending=False).head(10).to_frame("unique_products")

# ========================================================================
# 126.** Identify customers purchasing products from multiple categories.
# ========================================================================

# %%
cats_per_cust = d.groupby(["Customer ID", "Customer Name"])["Category"].nunique()
multi = cats_per_cust[cats_per_cust > 1]
print(f"{len(multi):,} of {len(cats_per_cust):,} customers "
      f"({len(multi)/len(cats_per_cust):.1%}) buy from more than one category")
print()
print(cats_per_cust.value_counts().sort_index().to_frame("customers")
      .rename_axis("categories_bought"))

# ========================================================================
# 127.** Calculate sales by customer segment.
# ========================================================================

# %%
d.groupby("Segment")["Sales"].sum().sort_values(ascending=False).to_frame("total_sales")

# ========================================================================
# 128.** Calculate profit by customer segment.
# ========================================================================

# %%
d.groupby("Segment")["Profit"].sum().sort_values(ascending=False).to_frame("total_profit")

# ========================================================================
# 129.** Compare Consumer, Corporate and Home Office segments.
# ========================================================================

# %%
seg = d.groupby("Segment").agg(
    customers=("Customer ID", "nunique"),
    orders=("Order ID", "nunique"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum"),
    avg_discount=("Discount", "mean"))
seg["margin_%"] = (seg["profit"] / seg["sales"] * 100).round(2)
seg["sales_per_customer"] = (seg["sales"] / seg["customers"]).round(0)
seg["avg_discount_%"] = (seg["avg_discount"] * 100).round(2)
seg.drop(columns="avg_discount").sort_values("sales", ascending=False)

# ========================================================================
# 130.** Identify which customer segment has the highest average order value.
# ========================================================================

# %%
seg_aov = d.groupby("Segment")["Sales"].sum() / d.groupby("Segment")["Order ID"].nunique()
print("Average order value by segment:")
print(seg_aov.round(2).to_string())
print()
print(f"Highest AOV segment: {seg_aov.idxmax()} (${seg_aov.max():,.2f})")

# ========================================================================
# 131.** Identify the most profitable customer segment.
# ========================================================================

# %%
print(f"Most profitable segment: {d.groupby('Segment')['Profit'].sum().idxmax()}")

# ========================================================================
# 132.** Calculate each customer's contribution to overall sales.
# ========================================================================

# %%
cust["sales_share_%"] = (cust["sales"] / cust["sales"].sum() * 100).round(4)
print(f"Top 10 customers = {cust['sales_share_%'].nlargest(10).sum():.2f}% of all sales")
cust.sort_values("sales", ascending=False).head(10)[["sales", "sales_share_%"]]

# ========================================================================
# 133.** Rank customers based on their total sales.
# ========================================================================

# %%
cust["rank"] = cust["sales"].rank(ascending=False, method="min").astype(int)
cust.sort_values("rank").head(10)[["sales", "profit", "rank"]]

# ========================================================================
# 134.** Perform customer segmentation using sales and profit.
# ========================================================================

# %%
# Simple rule-based segmentation using the median as the cut-off
med_sales = cust["sales"].median()
med_profit = cust["profit"].median()

def segment(row):
    high_s, high_p = row["sales"] >= med_sales, row["profit"] >= med_profit
    if high_s and high_p:
        return "Champion"
    if high_s and not high_p:
        return "Big but unprofitable"
    if not high_s and high_p:
        return "Small but profitable"
    return "Low value"

cust["customer_type"] = cust.apply(segment, axis=1)
summary = cust.groupby("customer_type").agg(
    customers=("sales", "size"),
    sales=("sales", "sum"),
    profit=("profit", "sum")).sort_values("sales", ascending=False)
summary["margin_%"] = (summary["profit"] / summary["sales"] * 100).round(2)
summary

# ========================================================================
# 135.** Identify customers who generate high sales but low profits.
# ========================================================================

# %%
high_low = cust[(cust["sales"] > med_sales) & (cust["profit"] < med_profit)]     .sort_values("sales", ascending=False)
high_low["margin_%"] = (high_low["profit"] / high_low["sales"] * 100).round(2)
print(f"{len(high_low)} customers generate above-median sales but below-median profit")
high_low.head(12)[["orders", "sales", "profit", "margin_%"]]

# ========================================================================
# Section 8 — Regional and Geographical Analysis
# ========================================================================

# ========================================================================
# 136.** Calculate total sales for each region.
# ========================================================================

# %%
d.groupby("Region")["Sales"].sum().sort_values(ascending=False).to_frame("total_sales")

# ========================================================================
# 137.** Calculate total profit for each region.
# ========================================================================

# %%
d.groupby("Region")["Profit"].sum().sort_values(ascending=False).to_frame("total_profit")

# ========================================================================
# 138.** Calculate profit margin for each region.
# ========================================================================

# %%
reg = d.groupby("Region").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
reg["margin_%"] = (reg["profit"] / reg["sales"] * 100).round(2)
reg.sort_values("margin_%", ascending=False)

# ========================================================================
# 139.** Identify the region with the highest sales.
# ========================================================================

# %%
print("Highest sales region:", d.groupby("Region")["Sales"].sum().idxmax())

# ========================================================================
# 140.** Identify the region with the highest profit.
# ========================================================================

# %%
print("Highest profit region:", d.groupby("Region")["Profit"].sum().idxmax())

# ========================================================================
# 141.** Identify regions generating negative profits.
# ========================================================================

# %%
neg_regions = d.groupby("Region")["Profit"].sum()
neg_regions = neg_regions[neg_regions < 0]
print(f"Regions in loss: {len(neg_regions)}")
print(neg_regions.round(2).to_string() if len(neg_regions) else "None – all four regions are profitable")

# ========================================================================
# 142.** Calculate sales by state and region.
# ========================================================================

# %%
state_region = d.groupby(["Region", "State"])["Sales"].sum().sort_values(ascending=False)
print(f"{len(state_region)} state/region combinations")
state_region.head(15).to_frame("total_sales")

# ========================================================================
# 143.** Identify the top five cities in each region based on sales.
# ========================================================================

# %%
city_sales = d.groupby(["Region", "City"])["Sales"].sum().reset_index()
top5_sales = city_sales.sort_values(["Region", "Sales"], ascending=[True, False])                        .groupby("Region").head(5)
top5_sales.reset_index(drop=True)

# ========================================================================
# 144.** Identify the top five cities in each region based on profit.
# ========================================================================

# %%
city_profit = d.groupby(["Region", "City"])["Profit"].sum().reset_index()
top5_profit = city_profit.sort_values(["Region", "Profit"], ascending=[True, False])                          .groupby("Region").head(5)
top5_profit.reset_index(drop=True)

# ========================================================================
# 145.** Compare sales performance across states.
# ========================================================================

# %%
states = d.groupby("State").agg(
    orders=("Order ID", "nunique"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum"))
states["margin_%"] = (states["profit"] / states["sales"] * 100).round(2)
states["sales_per_order"] = (states["sales"] / states["orders"]).round(0)
print("Summary of state performance:")
print(states[["sales", "profit", "margin_%"]].describe().round(2).to_string())
states.sort_values("sales", ascending=False).head(12)

# ========================================================================
# 146.** Identify states with high sales but low profit.
# ========================================================================

# %%
high_s = states["sales"].quantile(0.75)
problem = states[(states["sales"] > high_s) & (states["margin_%"] < 5)]     .sort_values("sales", ascending=False)
print(f"Threshold: sales > ${high_s:,.0f} and margin < 5%")
print(f"{len(problem)} states match:")
problem

# ========================================================================
# 147.** Identify states with low sales but high profit.
# ========================================================================

# %%
low_s = states["sales"].quantile(0.25)
gems = states[(states["sales"] < low_s) & (states["margin_%"] > 15)]     .sort_values("margin_%", ascending=False)
print(f"Threshold: sales < ${low_s:,.0f} and margin > 15%")
print(f"{len(gems)} states match:")
gems.head(12)

# ========================================================================
# 148.** Calculate the number of unique customers in each region.
# ========================================================================

# %%
d.groupby("Region")["Customer ID"].nunique().sort_values(ascending=False).to_frame("customers")

# ========================================================================
# 149.** Calculate average sales per customer in each region.
# ========================================================================

# %%
reg_cust = (d.groupby("Region")["Sales"].sum() /
            d.groupby("Region")["Customer ID"].nunique()).sort_values(ascending=False)
reg_cust.round(2).to_frame("sales_per_customer")

# ========================================================================
# 150.** Determine which region should receive additional marketing investment.
# ========================================================================

# %%
score = d.groupby("Region").agg(
    customers=("Customer ID", "nunique"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum"))
score["margin_%"] = (score["profit"] / score["sales"] * 100).round(2)
score["sales_per_customer"] = (score["sales"] / score["customers"]).round(0)
score["profit_per_customer"] = (score["profit"] / score["customers"]).round(0)
# rank: high margin and high profit per customer = best place to spend
score["investment_score"] = (score["margin_%"].rank() + score["profit_per_customer"].rank())
score.sort_values("investment_score", ascending=False)

# ========================================================================
# Section 9 — Time-Series Analysis
# ========================================================================

# ========================================================================
# 151.** Convert Order Date into a proper datetime format.
# ========================================================================

# %%
print("Before:", d["Order Date"].dtype)
d["Order Date"] = pd.to_datetime(d["Order Date"], format="%m/%d/%Y")
d["Ship Date"] = pd.to_datetime(d["Ship Date"], format="%m/%d/%Y")
print("After :", d["Order Date"].dtype)
d[["Order Date", "Ship Date"]].head()

# ========================================================================
# 152.** Extract the year from Order Date.
# ========================================================================

# %%
d["Year"] = d["Order Date"].dt.year
d["Year"].value_counts().sort_index().to_frame("rows")

# ========================================================================
# 153.** Extract the month from Order Date.
# ========================================================================

# %%
d["Month"] = d["Order Date"].dt.month
print("Rows per calendar month number:")
print(d["Month"].value_counts().sort_index().to_string())

# ========================================================================
# 154.** Extract the month name from Order Date.
# ========================================================================

# %%
d["Month Name"] = d["Order Date"].dt.month_name()
d.groupby("Month Name", observed=True)["Sales"].sum().reindex(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"]).to_frame("total_sales")

# ========================================================================
# 155.** Extract the quarter from Order Date.
# ========================================================================

# %%
d["Quarter"] = d["Order Date"].dt.quarter
d.groupby(["Year", "Quarter"])["Sales"].sum().to_frame("total_sales")

# ========================================================================
# 156.** Calculate total sales for each year.
# ========================================================================

# %%
yearly_sales = d.groupby("Year")["Sales"].sum()
yearly_sales.to_frame("total_sales")

# ========================================================================
# 157.** Calculate total profit for each year.
# ========================================================================

# %%
yearly_profit = d.groupby("Year")["Profit"].sum()
pd.DataFrame({"sales": yearly_sales, "profit": yearly_profit,
              "margin_%": (yearly_profit / yearly_sales * 100).round(2)})

# ========================================================================
# 158.** Calculate monthly sales for the entire dataset.
# ========================================================================

# %%
monthly = d.set_index("Order Date").resample("ME")["Sales"].sum()
monthly.to_frame("total_sales").head(12)

# ========================================================================
# 159.** Calculate monthly profit for the entire dataset.
# ========================================================================

# %%
monthly_profit = d.set_index("Order Date").resample("ME")["Profit"].sum()
monthly_profit.to_frame("total_profit").head(12)

# ========================================================================
# 160.** Identify the month with the highest sales.
# ========================================================================

# %%
month_sales = d.groupby(d["Order Date"].dt.to_period("M"))["Sales"].sum()
best_month = month_sales.idxmax()
print(f"Highest-sales month: {best_month}  (${month_sales.max():,.2f})")
print()
print("Top 5 months:")
month_sales.nlargest(5).to_frame("total_sales")

# ========================================================================
# 161.** Identify the month with the lowest sales.
# ========================================================================

# %%
worst_month = month_sales.idxmin()
print(f"Lowest-sales month: {worst_month}  (${month_sales.min():,.2f})")
print()
month_sales.nsmallest(5).to_frame("total_sales")

# ========================================================================
# 162.** Identify the month with the highest profit.
# ========================================================================

# %%
month_profit = d.groupby(d["Order Date"].dt.to_period("M"))["Profit"].sum()
print(f"Highest-profit month: {month_profit.idxmax()}  (${month_profit.max():,.2f})")
month_profit.nlargest(5).to_frame("total_profit")

# ========================================================================
# 163.** Compare annual sales performance.
# ========================================================================

# %%
annual = d.groupby("Year").agg(
    orders=("Order ID", "nunique"),
    customers=("Customer ID", "nunique"),
    sales=("Sales", "sum"),
    profit=("Profit", "sum"))
annual["margin_%"] = (annual["profit"] / annual["sales"] * 100).round(2)
annual["sales_per_order"] = (annual["sales"] / annual["orders"]).round(0)
annual

# ========================================================================
# 164.** Calculate year-over-year sales growth.
# ========================================================================

# %%
yoy = yearly_sales.to_frame("sales")
yoy["growth_%"] = (yoy["sales"].pct_change() * 100).round(2)
yoy["abs_growth"] = yoy["sales"].diff().round(2)
yoy

# ========================================================================
# 165.** Calculate year-over-year profit growth.
# ========================================================================

# %%
yoy_p = yearly_profit.to_frame("profit")
yoy_p["growth_%"] = (yoy_p["profit"].pct_change() * 100).round(2)
yoy_p["abs_growth"] = yoy_p["profit"].diff().round(2)
yoy_p

# ========================================================================
# 166.** Calculate quarterly sales for each year.
# ========================================================================

# %%
quarterly = d.pivot_table(index="Year", columns="Quarter", values="Sales", aggfunc="sum").round(0)
quarterly["TOTAL"] = quarterly.sum(axis=1).round(0)
quarterly

# ========================================================================
# 167.** Identify seasonal sales patterns.
# ========================================================================

# %%
season = d.groupby(d["Order Date"].dt.month)["Sales"].sum()
season.index = pd.to_datetime(season.index, format="%m").month_name()
season = season.reindex(["January", "February", "March", "April", "May", "June", "July",
                         "August", "September", "October", "November", "December"])
idx = (season / season.mean() * 100).round(1)

result = pd.DataFrame({"total_sales": season.round(0),
                       "index_vs_average": idx})
print("Seasonal index: 100 = an average month")
result

# ========================================================================
# 168.** Compare sales performance across different quarters.
# ========================================================================

# %%
q_sales = d.groupby("Quarter")["Sales"].sum()
q_df = q_sales.to_frame("total_sales")
q_df["share_%"] = (q_sales / q_sales.sum() * 100).round(2)
q_df["avg_per_year"] = (q_sales / d["Year"].nunique()).round(0)
q_df

# ========================================================================
# 169.** Calculate a three-month moving average of sales.
# ========================================================================

# %%
ma = monthly.to_frame("monthly_sales")
ma["3_month_MA"] = ma["monthly_sales"].rolling(window=3).mean().round(2)
ma.tail(12)

# ========================================================================
# 170.** Calculate a three-month moving average of profit.
# ========================================================================

# %%
ma_p = monthly_profit.to_frame("monthly_profit")
ma_p["3_month_MA"] = ma_p["monthly_profit"].rolling(window=3).mean().round(2)
ma_p.tail(12)

# ========================================================================
# 171.** Plot monthly sales trends using a line chart.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(13, 4.8))
ax.plot(monthly.index, monthly.values, marker="o", ms=3, lw=1.4, color="#4c72b0",
        label="monthly sales")
ax.plot(ma.index, ma["3_month_MA"], lw=2.2, color="crimson", label="3-month moving average")
ax.set_title("Monthly sales trend (2014–2017)")
ax.set_ylabel("Sales ($)")
ax.legend()
plt.tight_layout()
plt.show()

# ========================================================================
# 172.** Plot monthly profit trends using a line chart.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(13, 4.8))
ax.plot(monthly_profit.index, monthly_profit.values, marker="o", ms=3, lw=1.4,
        color="#55a868", label="monthly profit")
ax.plot(ma_p.index, ma_p["3_month_MA"], lw=2.2, color="crimson", label="3-month moving average")
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_title("Monthly profit trend (2014–2017)")
ax.set_ylabel("Profit ($)")
ax.legend()
plt.tight_layout()
plt.show()

# ========================================================================
# 173.** Determine whether sales are increasing or decreasing over time.
# ========================================================================

# %%
first_year, last_year = yearly_sales.index.min(), yearly_sales.index.max()
growth = (yearly_sales.iloc[-1] / yearly_sales.iloc[0] - 1) * 100

# Linear trend on the monthly series
x = np.arange(len(monthly))
slope = np.polyfit(x, monthly.values, 1)[0]

print(f"Sales {first_year}: ${yearly_sales.iloc[0]:,.0f}")
print(f"Sales {last_year}: ${yearly_sales.iloc[-1]:,.0f}")
print(f"Total growth: {growth:+.1f}%")
print(f"Monthly trend slope: ${slope:+,.0f} per month")
print()
print("Verdict: sales are INCREASING" if slope > 0 else "Verdict: sales are DECREASING")

# ========================================================================
# 174.** Identify months where sales increased but profit decreased.
# ========================================================================

# %%
mm = pd.DataFrame({"sales": monthly, "profit": monthly_profit})
mm["sales_change_%"] = mm["sales"].pct_change() * 100
mm["profit_change_%"] = mm["profit"].pct_change() * 100

divergent = mm[(mm["sales_change_%"] > 0) & (mm["profit_change_%"] < 0)]
print(f"{len(divergent)} of {len(mm)-1} month-on-month transitions show "
      f"rising sales but falling profit:")
divergent.round(2)

# ========================================================================
# 175.** Recommend business strategies based on seasonal trends.
# ========================================================================

# %%
mm = pd.DataFrame({"sales": monthly, "profit": monthly_profit})
mm["month"] = mm.index.month
mm["margin_%"] = (mm["profit"] / mm["sales"] * 100).round(2)

by_month = mm.groupby("month").agg(
    avg_sales=("sales", "mean"),
    avg_profit=("profit", "mean"),
    avg_margin=("margin_%", "mean")).round(0)
by_month.index = pd.to_datetime(by_month.index, format="%m").month_name()
by_month.reindex(["January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December"])

# ========================================================================
# Section 10 — Order and Shipping Analysis
# ========================================================================

# ========================================================================
# 176.** Calculate the total number of unique orders.
# ========================================================================

# %%
print(f"Unique orders: {d['Order ID'].nunique():,}")
print(f"Average order lines per order: {len(d) / d['Order ID'].nunique():.2f}")

# ========================================================================
# 177.** Calculate the average number of products per order.
# ========================================================================

# %%
items_per_order = d.groupby("Order ID")["Quantity"].sum()
lines_per_order = d.groupby("Order ID").size()

print(f"Average line items per order : {lines_per_order.mean():.2f}")
print(f"Average units per order      : {items_per_order.mean():.2f}")
print(f"Median units per order       : {items_per_order.median():.0f}")

# ========================================================================
# 178.** Identify the largest order based on total sales.
# ========================================================================

# %%
order_totals = d.groupby("Order ID").agg(
    sales=("Sales", "sum"),
    profit=("Profit", "sum"),
    lines=("Row ID", "size"),
    customer=("Customer Name", "first")).sort_values("sales", ascending=False)

print("Largest order:")
order_totals.head(1)

# ========================================================================
# 179.** Identify the smallest order based on total sales.
# ========================================================================

# %%
print("Smallest order:")
order_totals.tail(1)

# ========================================================================
# 180.** Calculate total sales per order.
# ========================================================================

# %%
print(f"Orders: {len(order_totals):,}")
order_totals["sales"].describe().round(2).to_frame("sales_per_order")

# ========================================================================
# 181.** Calculate total profit per order.
# ========================================================================

# %%
order_totals["profit"].describe().round(2).to_frame("profit_per_order")

# ========================================================================
# 182.** Identify orders containing multiple product categories.
# ========================================================================

# %%
cats_per_order = d.groupby("Order ID")["Category"].nunique()
multi_cat = cats_per_order[cats_per_order > 1]
print(f"{len(multi_cat):,} of {len(cats_per_order):,} orders "
      f"({len(multi_cat)/len(cats_per_order):.1%}) contain more than one category")
print()
print(cats_per_order.value_counts().sort_index().to_frame("orders")
      .rename_axis("categories_in_order"))

# ========================================================================
# 183.** Identify the most frequently used shipping mode.
# ========================================================================

# %%
ship_counts = d["Ship Mode"].value_counts()
print(f"Most used shipping mode: {ship_counts.idxmax()} "
      f"({ship_counts.max():,} rows, {ship_counts.max()/len(d):.1%})")
ship_counts.to_frame("rows")

# ========================================================================
# 184.** Calculate total sales by shipping mode.
# ========================================================================

# %%
d.groupby("Ship Mode")["Sales"].sum().sort_values(ascending=False).to_frame("total_sales")

# ========================================================================
# 185.** Calculate total profit by shipping mode.
# ========================================================================

# %%
ship = d.groupby("Ship Mode").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
ship["margin_%"] = (ship["profit"] / ship["sales"] * 100).round(2)
ship.sort_values("profit", ascending=False)

# ========================================================================
# 186.** Calculate the average shipping duration using Ship Date and Order Date.
# ========================================================================

# %%
d["Ship Days"] = (d["Ship Date"] - d["Order Date"]).dt.days
print(f"Average shipping duration: {d['Ship Days'].mean():.2f} days")
print(f"Median                   : {d['Ship Days'].median():.0f} days")
print(f"Minimum / maximum        : {d['Ship Days'].min()} / {d['Ship Days'].max()} days")

# ========================================================================
# 187.** Identify orders with the longest shipping duration.
# ========================================================================

# %%
print("Longest shipping durations:")
d.nlargest(10, "Ship Days")[["Order ID", "Order Date", "Ship Date", "Ship Days",
                             "Ship Mode", "Customer Name"]]

# ========================================================================
# 188.** Identify orders with the shortest shipping duration.
# ========================================================================

# %%
print("Shortest shipping durations:")
d.nsmallest(10, "Ship Days")[["Order ID", "Order Date", "Ship Date", "Ship Days",
                              "Ship Mode", "Customer Name"]]

# ========================================================================
# 189.** Compare shipping duration across different shipping modes.
# ========================================================================

# %%
by_mode = d.groupby("Ship Mode")["Ship Days"].agg(["count", "mean", "median", "min", "max"]).round(2)
by_mode.sort_values("mean")

# ========================================================================
# 190.** Determine whether shipping mode has any relationship with order profitability.
# ========================================================================

# %%
ship_test = d.groupby("Ship Mode").agg(
    rows=("Profit", "size"),
    avg_profit_per_row=("Profit", "mean"),
    avg_margin=("Profit Margin %", "mean"),
    avg_discount=("Discount", lambda s: s.mean() * 100),
    avg_order_value=("Sales", "mean")).round(2)
ship_test.sort_values("avg_profit_per_row", ascending=False)

# ========================================================================
# Section 11 — Advanced Pandas Operations
# ========================================================================

# ========================================================================
# 191.** Use groupby() to calculate sales by category.
# ========================================================================

# %%
d.groupby("Category")["Sales"].sum().sort_values(ascending=False).to_frame("total_sales")

# ========================================================================
# 192.** Use groupby() to calculate profit by region.
# ========================================================================

# %%
d.groupby("Region")["Profit"].sum().sort_values(ascending=False).to_frame("total_profit")

# ========================================================================
# 193.** Use multiple columns in groupby() to calculate sales by Region and Category.
# ========================================================================

# %%
multi = d.groupby(["Region", "Category"])["Sales"].sum().unstack().round(0)
multi["TOTAL"] = multi.sum(axis=1).round(0)
multi

# ========================================================================
# 194.** Use pivot_table() to create a Region versus Category sales summary.
# ========================================================================

# %%
region_category = d.pivot_table(index="Region", columns="Category",
                                values="Sales", aggfunc="sum", margins=True,
                                margins_name="TOTAL").round(0)
region_category

# ========================================================================
# 195.** Create a pivot table showing profit by Segment and Category.
# ========================================================================

# %%
segment_category = d.pivot_table(index="Segment", columns="Category",
                                 values="Profit", aggfunc="sum",
                                 margins=True, margins_name="TOTAL").round(0)
segment_category

# ========================================================================
# 196.** Use crosstab() to count orders by Segment and Ship Mode.
# ========================================================================

# %%
pd.crosstab(d["Segment"], d["Ship Mode"], values=d["Order ID"],
            aggfunc="nunique", margins=True, margins_name="TOTAL").fillna(0).astype(int)

# ========================================================================
# 197.** Use sort_values() to identify the top 20 products by sales.
# ========================================================================

# %%
prod.reset_index().sort_values("sales", ascending=False).head(20)[
    ["Product Name", "Category", "sales", "profit"]]

# ========================================================================
# 198.** Use nlargest() to find the top 10 customers by profit.
# ========================================================================

# %%
cust.nlargest(10, "profit")[["orders", "sales", "profit"]]

# ========================================================================
# 199.** Use nsmallest() to find the 10 least profitable products.
# ========================================================================

# %%
prod.reset_index().nsmallest(10, "profit")[["Product Name", "Category", "sales", "profit"]]

# ========================================================================
# 200.** Use apply() to calculate a custom profit classification.
# ========================================================================

# %%
def classify_profit(p):
    if p < 0:
        return "Loss"
    if p < 20:
        return "Low margin"
    if p < 100:
        return "Medium margin"
    return "High margin"

d["Profit Class"] = d["Profit"].apply(classify_profit)

print(d["Profit Class"].value_counts().to_string())
print()
d[["Profit", "Profit Class"]].head(6)

# ========================================================================
# 201.** Use map() to convert numeric discount values into discount categories.
# ========================================================================

# %%
def discount_band(x):
    if x == 0:
        return "No discount"
    if x <= 0.10:
        return "Low (1-10%)"
    if x <= 0.20:
        return "Medium (11-20%)"
    if x <= 0.40:
        return "High (21-40%)"
    return "Very high (41%+)"

d["Discount Band"] = d["Discount"].map(discount_band)

print(d["Discount Band"].value_counts().to_string())
print()
d.groupby("Discount Band")[["Sales", "Profit"]].sum().round(0)

# ========================================================================
# 202.** Use cut() to divide sales into Low, Medium and High sales groups.
# ========================================================================

# %%
d["Sales Group"] = pd.cut(d["Sales"], bins=[0, 100, 500, np.inf],
                          labels=["Low (<$100)", "Medium ($100-500)", "High (>$500)"])
summary = d.groupby("Sales Group", observed=True).agg(
    rows=("Sales", "size"),
    total_sales=("Sales", "sum"),
    total_profit=("Profit", "sum"))
summary["margin_%"] = (summary["total_profit"] / summary["total_sales"] * 100).round(2)
summary

# ========================================================================
# 203.** Use qcut() to divide customers into four groups based on sales.
# ========================================================================

# %%
cust["sales_quartile"] = pd.qcut(cust["sales"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
quart = cust.groupby("sales_quartile", observed=True).agg(
    customers=("sales", "size"),
    min_sales=("sales", "min"),
    max_sales=("sales", "max"),
    total_profit=("profit", "sum")).round(0)
quart

# ========================================================================
# 204.** Use transform() to calculate each product's percentage contribution to its category's sales.
# ========================================================================

# %%
prod["category_sales"] = prod.groupby("Category")["sales"].transform("sum")
prod["share_of_category_%"] = (prod["sales"] / prod["category_sales"] * 100).round(3)
prod.reset_index().nlargest(10, "share_of_category_%")[
    ["Product Name", "Category", "sales", "share_of_category_%"]]

# ========================================================================
# 205.** Use rank() to rank products within each category.
# ========================================================================

# %%
prod["rank_in_category"] = prod.groupby("Category")["sales"]                                .rank(ascending=False, method="min").astype(int)
print("Top 3 products in each category by sales:")
prod.reset_index().query("rank_in_category <= 3")[
    ["Category", "Product Name", "sales", "rank_in_category"]].sort_values(
    ["Category", "rank_in_category"])

# ========================================================================
# 206.** Use merge() to combine separate customer and sales summary DataFrames.
# ========================================================================

# %%
customer_summary = d.groupby("Customer ID").agg(
    orders=("Order ID", "nunique"),
    total_sales=("Sales", "sum")).reset_index()

# A second, independent summary – say average discount per customer
discount_summary = d.groupby("Customer ID")["Discount"].mean().reset_index()
discount_summary.columns = ["Customer ID", "avg_discount"]

merged = customer_summary.merge(discount_summary, on="Customer ID", how="inner")
print("Merged shape:", merged.shape)
merged.sort_values("total_sales", ascending=False).head(8)

# ========================================================================
# 207.** Use melt() to convert a wide-format sales summary into long format.
# ========================================================================

# %%
wide = (d.groupby(["Region", "Category"])[["Sales", "Profit"]].sum()
          .reset_index()
          .pivot(index="Region", columns="Category", values="Sales"))
print("WIDE format:")
display_wide = wide.round(0)

long = (d.groupby("Category")[["Sales", "Profit"]].sum()
          .reset_index()
          .melt(id_vars="Category", var_name="metric", value_name="amount"))
print("LONG format (sales vs profit per category):")
long

# ========================================================================
# 208.** Use filter() to select products with sales greater than a specified threshold.
# ========================================================================

# %%
print("IMPORTANT: DataFrame.filter() filters by LABELS (column or index names), not by")
print("values. It cannot express 'sales > threshold'. It is still useful for selecting")
print("columns by pattern:")
print()
print(d.filter(like="Sales").columns.tolist())
print()
print("For a value condition, boolean indexing is the correct tool:")
products_df = prod.reset_index()
big_products = products_df[products_df["sales"] > 10_000]
print(f"Products with sales above $10,000: {len(big_products)}")
big_products.sort_values("sales", ascending=False)[["Product Name", "sales", "profit"]].head(10)

# ========================================================================
# 209.** Use query() to identify transactions where Profit is negative and Discount is greater than 0.2.
# ========================================================================

# %%
bad_deals = d.query("Profit < 0 and Discount > 0.2")
print(f"{len(bad_deals):,} transactions match (Profit < 0 and Discount > 0.2)")
print(f"Combined loss: ${bad_deals['Profit'].sum():,.2f}")
bad_deals.nsmallest(10, "Profit")[["Order ID", "Product Name", "Category",
                                   "Sales", "Discount", "Profit"]]

# ========================================================================
# 210.** Use resample() to calculate monthly sales after setting Order Date as the index.
# ========================================================================

# %%
monthly_resampled = (d.set_index("Order Date")
                       .resample("ME")["Sales"]
                       .sum())
print(f"{len(monthly_resampled)} months")
monthly_resampled.to_frame("monthly_sales").tail(12)

# ========================================================================
# Section 12 — Data Visualization
# ========================================================================

# ========================================================================
# 211.** Create a bar chart showing total sales by category.
# ========================================================================

# %%
cat_sales = d.groupby("Category")["Sales"].sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(cat_sales.index, cat_sales.values, color=["#4c72b0", "#55a868", "#c44e52"])
ax.bar_label(bars, labels=[f"${v/1000:.0f}k" for v in cat_sales.values], padding=3)
ax.set_title("Total sales by category")
ax.set_ylabel("Sales ($)")
ax.set_ylim(0, cat_sales.max() * 1.12)
plt.tight_layout()
plt.show()

# ========================================================================
# 212.** Create a bar chart showing total profit by category.
# ========================================================================

# %%
cat_profit = d.groupby("Category")["Profit"].sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(cat_profit.index, cat_profit.values,
              color=["#55a868" if v > 0 else "#c44e52" for v in cat_profit.values])
ax.bar_label(bars, labels=[f"${v/1000:.0f}k" for v in cat_profit.values], padding=3)
ax.set_title("Total profit by category")
ax.set_ylabel("Profit ($)")
ax.set_ylim(0, cat_profit.max() * 1.12)
plt.tight_layout()
plt.show()

# ========================================================================
# 213.** Create a pie chart showing category-wise sales contribution.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.pie(cat_sales.values, labels=cat_sales.index, autopct="%1.1f%%", startangle=140,
       colors=["#4c72b0", "#55a868", "#c44e52"],
       wedgeprops={"edgecolor": "white", "linewidth": 2}, explode=[0.03, 0.03, 0.03])
ax.set_title("Category-wise sales contribution")
plt.tight_layout()
plt.show()

# ========================================================================
# 214.** Create a horizontal bar chart showing the top 10 products by sales.
# ========================================================================

# %%
top10 = prod.reset_index().nlargest(10, "sales")
labels = [n[:42] + "…" if len(n) > 42 else n for n in top10["Product Name"]]

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.barh(labels[::-1], top10["sales"][::-1], color="#4c72b0")
ax.set_xlabel("Sales ($)")
ax.set_title("Top 10 products by sales")
plt.tight_layout()
plt.show()

# ========================================================================
# 215.** Create a horizontal bar chart showing the top 10 products by profit.
# ========================================================================

# %%
top10p = prod.reset_index().nlargest(10, "profit")
labels = [n[:42] + "…" if len(n) > 42 else n for n in top10p["Product Name"]]

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.barh(labels[::-1], top10p["profit"][::-1], color="#55a868")
ax.set_xlabel("Profit ($)")
ax.set_title("Top 10 products by profit")
plt.tight_layout()
plt.show()

# ========================================================================
# 216.** Create a bar chart comparing sales and profit across regions.
# ========================================================================

# %%
region = d.groupby("Region")[["Sales", "Profit"]].sum()
x = np.arange(len(region))
w = 0.38

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.bar(x - w/2, region["Sales"], w, label="Sales", color="#4c72b0")
ax.bar(x + w/2, region["Profit"], w, label="Profit", color="#55a868")
ax.set_xticks(x)
ax.set_xticklabels(region.index)
ax.set_ylabel("$")
ax.set_title("Sales and profit by region")
ax.legend()
plt.tight_layout()
plt.show()

# ========================================================================
# 217.** Create a line chart showing yearly sales trends.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(yearly_sales.index, yearly_sales.values, marker="o", lw=2.4, color="#4c72b0")
for yr, v in yearly_sales.items():
    ax.annotate(f"${v/1000:.0f}k", (yr, v), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=9)
ax.set_title("Yearly sales trend")
ax.set_ylabel("Sales ($)")
ax.set_xticks(yearly_sales.index)
plt.tight_layout()
plt.show()

# ========================================================================
# 218.** Create a line chart showing monthly sales trends.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.plot(monthly.index, monthly.values, lw=1.6, color="#4c72b0")
ax.fill_between(monthly.index, monthly.values, alpha=0.18, color="#4c72b0")
ax.set_title("Monthly sales trend")
ax.set_ylabel("Sales ($)")
plt.tight_layout()
plt.show()

# ========================================================================
# 219.** Create a heatmap showing sales by Region and Category.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(8, 4.8))
sns.heatmap(d.pivot_table(index="Region", columns="Category", values="Sales",
                          aggfunc="sum") / 1000,
            annot=True, fmt=".0f", cmap="Blues", linewidths=0.6,
            cbar_kws={"label": "sales ($ thousands)"}, ax=ax)
ax.set_title("Sales by region and category ($ thousands)")
plt.tight_layout()
plt.show()

# ========================================================================
# 220.** Create a heatmap showing profit by Sub-Category and Region.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 7))
pivot = d.pivot_table(index="Sub-Category", columns="Region", values="Profit", aggfunc="sum") / 1000
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0, linewidths=0.5,
            cbar_kws={"label": "profit ($ thousands)"}, ax=ax)
ax.set_title("Profit by sub-category and region ($ thousands)")
plt.tight_layout()
plt.show()

# ========================================================================
# 221.** Create a scatter plot showing Sales versus Profit.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.scatter(d["Sales"], d["Profit"], s=7, alpha=0.3, color="#4c72b0")
ax.axhline(0, color="crimson", lw=1.1, ls="--")
ax.set_xlim(0, 5000)
ax.set_ylim(-2000, 2000)
ax.set_xlabel("Sales ($)")
ax.set_ylabel("Profit ($)")
ax.set_title("Sales vs Profit (zoom to $5,000 / ±$2,000)")
plt.tight_layout()
plt.show()

# ========================================================================
# 222.** Create a scatter plot showing Discount versus Profit.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.scatter(d["Discount"] * 100, d["Profit"], s=7, alpha=0.3, color="#c44e52")
ax.axhline(0, color="black", lw=1.1)
ax.set_xlabel("Discount (%)")
ax.set_ylabel("Profit ($)")
ax.set_title("Discount vs Profit")
ax.set_ylim(-2000, 2000)
plt.tight_layout()
plt.show()

# ========================================================================
# 223.** Create a histogram showing the distribution of Sales.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 4.4))
sns.histplot(d["Sales"], bins=80, ax=ax, color="#4c72b0")
ax.set_xlim(0, 2000)
ax.set_title("Distribution of sales (clipped at $2,000)")
ax.set_xlabel("Sales ($)")
print("The distribution is extremely right-skewed: median $"
      f"{d['Sales'].median():.0f} vs mean ${d['Sales'].mean():.0f}.")
plt.tight_layout()
plt.show()

# ========================================================================
# 224.** Create a histogram showing the distribution of Profit.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 4.4))
sns.histplot(d["Profit"], bins=100, ax=ax, color="#55a868")
ax.axvline(0, color="crimson", ls="--", lw=1.4, label="break-even")
ax.set_xlim(-500, 1000)
ax.set_title("Distribution of profit (clipped at ±$1,000)")
ax.legend()
plt.tight_layout()
plt.show()
print(f"{(d['Profit'] < 0).mean():.1%} of order lines lose money.")

# ========================================================================
# 225.** Create a box plot showing sales distribution across categories.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 4.8))
sns.boxplot(data=d, x="Category", y="Sales", ax=ax, palette="Set2", showfliers=False)
ax.set_title("Sales distribution by category (outliers hidden)")
ax.set_ylabel("Sales ($)")
plt.tight_layout()
plt.show()

# ========================================================================
# 226.** Create a box plot showing profit distribution across regions.
# ========================================================================

# %%
fig, ax = plt.subplots(figsize=(9, 4.8))
sns.boxplot(data=d, x="Region", y="Profit", ax=ax, palette="Set3", showfliers=False)
ax.axhline(0, color="crimson", ls="--", lw=1.2)
ax.set_title("Profit distribution by region (outliers hidden)")
ax.set_ylabel("Profit ($)")
plt.tight_layout()
plt.show()

# ========================================================================
# 227.** Create a stacked bar chart showing category-wise sales by region.
# ========================================================================

# %%
stack = d.pivot_table(index="Region", columns="Category", values="Sales", aggfunc="sum")
fig, ax = plt.subplots(figsize=(9, 5))
stack.plot(kind="bar", stacked=True, ax=ax, color=["#4c72b0", "#55a868", "#c44e52"],
           edgecolor="white")
ax.set_title("Category-wise sales stacked by region")
ax.set_ylabel("Sales ($)")
ax.set_xlabel("")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ========================================================================
# 228.** Create a count plot showing the number of orders by shipping mode.
# ========================================================================

# %%
orders_by_ship = d.groupby("Ship Mode")["Order ID"].nunique().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 4.4))
bars = ax.bar(orders_by_ship.index, orders_by_ship.values,
              color=sns.color_palette("Blues_d", len(orders_by_ship)))
ax.bar_label(bars, labels=[f"{v:,}" for v in orders_by_ship.values], padding=3)
ax.set_title("Number of unique orders by shipping mode")
ax.set_ylabel("orders")
ax.set_xlabel("")
plt.tight_layout()
plt.show()

# ========================================================================
# 229.** Create a treemap showing category and sub-category sales distribution.
# ========================================================================

# %%
def treemap(ax, values, labels, x=0, y=0, w=1, h=1, colors=None, depth=0):
    """Simple slice-and-dice treemap (no external dependency needed)."""
    total = sum(values)
    if total <= 0:
        return
    # alternate the slicing direction at each depth
    horizontal = (depth % 2 == 0)
    pos = y if horizontal else x
    span = h if horizontal else w
    for i, (v, lab) in enumerate(zip(values, labels)):
        frac = v / total
        size = span * frac
        if horizontal:
            rect = plt.Rectangle((x, pos), w, size, facecolor=colors[i % len(colors)],
                                 edgecolor="white", lw=1.4)
            ax.add_patch(rect)
            if size > 0.09:
                ax.text(x + w/2, pos + size/2, f"{lab}\n${v/1000:,.0f}k",
                        ha="center", va="center", fontsize=8.5)
        else:
            rect = plt.Rectangle((pos, y), size, h, facecolor=colors[i % len(colors)],
                                 edgecolor="white", lw=1.4)
            ax.add_patch(rect)
            if size > 0.09:
                ax.text(pos + size/2, y + h/2, f"{lab}\n${v/1000:,.0f}k",
                        ha="center", va="center", fontsize=8.5)
        pos += size

sub_sales = d.groupby("Sub-Category")["Sales"].sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 6.5))
treemap(ax, sub_sales.values, sub_sales.index,
        colors=["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#937860", "#da8bc3"])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.set_title("Treemap of sales by sub-category (area = share of sales)", fontsize=12)
plt.tight_layout()
plt.show()

# ========================================================================
# 230.** Create a correlation heatmap for numerical columns.
# ========================================================================

# %%
num = d.select_dtypes("number").drop(columns=["Row ID"], errors="ignore")
corr = num.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True,
            linewidths=0.5, annot_kws={"size": 8}, cbar_kws={"shrink": 0.75}, ax=ax)
ax.set_title("Correlation heatmap – numerical columns")
plt.tight_layout()
plt.show()

print("Correlations with Profit (sorted):")
corr["Profit"].drop("Profit").sort_values().round(3).to_frame("corr_with_profit")

# ========================================================================
# Section 13 — Advanced Business Intelligence Questions
# ========================================================================

# ========================================================================
# 231.** Which products generate the highest revenue but contribute very little to overall profit?
# ========================================================================

# %%
pr = prod.reset_index()
pr["profit_share_%"] = (pr["profit"] / pr["profit"].sum() * 100).round(3)

candidates = pr[(pr["sales"] > pr["sales"].quantile(0.90)) & (pr["profit_share_%"] < 0.05)]     .sort_values("sales", ascending=False)
print(f"Top-10%-by-sales products that contribute <0.05% of total profit: {len(candidates)}")
candidates.head(12)[["Product Name", "Category", "sales", "profit", "profit_share_%"]]

# ========================================================================
# 232.** Which products should the company consider discontinuing based on consistent losses?
# ========================================================================

# %%
# "Consistent" = negative total profit AND losing on more than 60% of its order lines
consistency = d.groupby(["Product ID", "Product Name"]).agg(
    rows=("Profit", "size"),
    loss_rows=("Profit", lambda s: (s < 0).sum()),
    total_profit=("Profit", "sum"),
    total_sales=("Sales", "sum")).reset_index()
consistency["loss_rate_%"] = (consistency["loss_rows"] / consistency["rows"] * 100).round(1)

discontinue = consistency[(consistency["total_profit"] < 0) &
                          (consistency["loss_rate_%"] > 60)]     .sort_values("total_profit")
print(f"{len(discontinue)} products lose money and lose it on 60%+ of their orders")
print(f"Total profit recoverable if dropped: ${-discontinue['total_profit'].sum():,.0f}")
discontinue.head(12)[["Product Name", "total_sales", "total_profit", "loss_rate_%"]]

# ========================================================================
# 233.** Which categories have the highest sales growth?
# ========================================================================

# %%
growth = d.pivot_table(index="Year", columns="Category", values="Sales", aggfunc="sum")
growth_pct = growth.pct_change() * 100
result = growth_pct.round(1)
result.loc["CAGR 2014-2017 %"] = ((growth.iloc[-1] / growth.iloc[0]) ** (1/3) - 1) * 100
result.round(1)

# ========================================================================
# 234.** Which categories have the highest profit margins?
# ========================================================================

# %%
m = d.groupby("Category").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
m["margin_%"] = (m["profit"] / m["sales"] * 100).round(2)
m.sort_values("margin_%", ascending=False)

# ========================================================================
# 235.** Does a higher sales volume necessarily result in higher profit?
# ========================================================================

# %%
print("Correlation sales vs profit (order lines): {:.3f}".format(d["Sales"].corr(d["Profit"])))
print("Correlation sales vs profit (products)   : {:.3f}".format(
    prod["sales"].corr(prod["profit"])))
print("Correlation discount vs profit (rows)    : {:.3f}".format(
    d["Discount"].corr(d["Profit"])))
print()
bins = pd.qcut(d["Sales"], 10, labels=[f"D{i}" for i in range(1, 11)])
decile = d.groupby(bins, observed=True).agg(
    avg_sales=("Sales", "mean"),
    avg_profit=("Profit", "mean"),
    avg_discount=("Discount", "mean"),
    total_sales=("Sales", "sum"),
    total_profit=("Profit", "sum"))
decile["margin_%"] = (decile["total_profit"] / decile["total_sales"] * 100).round(1)
print("Average profit and margin by sales decile (D1 = smallest orders, D10 = largest):")
display(decile[["avg_sales", "avg_profit", "avg_discount", "margin_%"]].round(2))
print()
print("Answer: NOT NECESSARILY. Average profit rises with size (D1 -$0.27 -> D10 $181),")
print("but MARGIN does not: it peaks in the mid deciles (D3-D5 = 18-22%) and drops to")
print("7.7% in D9, because the largest orders carry deeper discounts. Volume buys profit")
print("dollars, not profit quality.")

# ========================================================================
# 236.** Are high-discount products more likely to generate losses?
# ========================================================================

# %%
bins = pd.cut(d["Discount"], bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.5, 0.9],
              labels=["0%", "1-10%", "11-20%", "21-30%", "31-50%", "51%+"])
risk = d.groupby(bins, observed=True).agg(
    rows=("Profit", "size"),
    loss_rate=("Profit", lambda s: round((s < 0).mean() * 100, 1)),
    avg_profit=("Profit", "mean")).round(2)
risk

# ========================================================================
# 237.** Which customer segment generates the highest revenue per order?
# ========================================================================

# %%
rpo = d.groupby("Segment")["Sales"].sum() / d.groupby("Segment")["Order ID"].nunique()
print("Revenue per order by segment:")
print(rpo.round(2).to_string())
print()
print(f"Highest: {rpo.idxmax()} (${rpo.max():,.2f} per order)")

# ========================================================================
# 238.** Which region has the best balance between sales and profitability?
# ========================================================================

# %%
bal = d.groupby("Region").agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
bal["margin_%"] = (bal["profit"] / bal["sales"] * 100).round(2)
bal["sales_rank"] = bal["sales"].rank(ascending=False).astype(int)
bal["margin_rank"] = bal["margin_%"].rank(ascending=False).astype(int)
bal["combined_rank"] = bal["sales_rank"] + bal["margin_rank"]
bal.sort_values("combined_rank")

# ========================================================================
# 239.** Which products are popular but financially unattractive?
# ========================================================================

# %%
pr = prod.reset_index()
pr["orders"] = pr["Product ID"].map(d.groupby("Product ID")["Order ID"].nunique())

popular_bad = pr[(pr["orders"] >= pr["orders"].quantile(0.90)) & (pr["margin_%"] < 0)]     .sort_values("sales", ascending=False)
print(f"Popular products (top 10% by order count) with negative margin: {len(popular_bad)}")
popular_bad.head(12)[["Product Name", "Category", "orders", "sales", "profit", "margin_%"]]

# ========================================================================
# 240.** Which customers contribute most to total company profit?
# ========================================================================

# %%
total_profit = cust["profit"].sum()
top = cust.nlargest(10, "profit").copy()
top["%_of_total_profit"] = (top["profit"] / total_profit * 100).round(2)
print(f"Top 10 customers contribute {top['%_of_total_profit'].sum():.1f}% of total profit")
top[["orders", "sales", "profit", "%_of_total_profit"]]

# ========================================================================
# 241.** What percentage of total profit is generated by the top 20% of customers?
# ========================================================================

# %%
by_profit = cust.sort_values("profit", ascending=False)
n20 = int(len(by_profit) * 0.20)
share = by_profit["profit"].iloc[:n20].sum() / by_profit["profit"].sum() * 100
print(f"Top 20% of customers ({n20:,} of {len(by_profit):,}) generate {share:.1f}% of profit")
print()
by_sales = cust.sort_values("sales", ascending=False)
share_sales = by_sales["profit"].iloc[:n20].sum() / by_sales["profit"].sum() * 100
print(f"For comparison, the top 20% by SALES generate {share_sales:.1f}% of profit")

# ========================================================================
# 242.** What percentage of total sales is generated by the top 20% of products?
# ========================================================================

# %%
by_sales = prod.sort_values("sales", ascending=False)
n20p = int(len(by_sales) * 0.20)
share = by_sales["sales"].iloc[:n20p].sum() / by_sales["sales"].sum() * 100
print(f"Top 20% of products ({n20p:,} of {len(by_sales):,}) generate {share:.1f}% of sales")

# ========================================================================
# 243.** Identify the most profitable combination of Region, Category and Segment.
# ========================================================================

# %%
combo = d.groupby(["Region", "Category", "Segment"]).agg(
    sales=("Sales", "sum"), profit=("Profit", "sum"), rows=("Profit", "size"))
combo["margin_%"] = (combo["profit"] / combo["sales"] * 100).round(2)
combo.nlargest(8, "profit")

# ========================================================================
# 244.** Identify the least profitable combination of Region, Category and Segment.
# ========================================================================

# %%
combo.nsmallest(8, "profit")

# ========================================================================
# 245.** Which shipping mode generates the highest profit per order?
# ========================================================================

# %%
ppo = d.groupby("Ship Mode")["Profit"].sum() / d.groupby("Ship Mode")["Order ID"].nunique()
ppo = ppo.sort_values(ascending=False)
print("Profit per order by shipping mode:")
print(ppo.round(2).to_string())
print()
print(f"Highest: {ppo.idxmax()} (${ppo.max():,.2f} per order)")

# ========================================================================
# 246.** Are there specific months where the business consistently experiences losses?
# ========================================================================

# %%
mm = pd.DataFrame({"sales": monthly, "profit": monthly_profit})
mm["year"] = mm.index.year
mm["month"] = mm.index.month

pivot = mm.pivot_table(index="month", columns="year", values="profit")
pivot.index = pd.to_datetime(pivot.index, format="%m").month_name()
pivot = pivot.reindex(["January", "February", "March", "April", "May", "June", "July",
                       "August", "September", "October", "November", "December"]).round(0)

loss_months = (pivot < 0).sum(axis=1)
print("Months that lost money (count of years, out of 4):")
print(loss_months[loss_months > 0].to_string())
print()
pivot

# ========================================================================
# 247.** Identify products that perform well in one region but poorly in another.
# ========================================================================

# %%
reg_prod = d.pivot_table(index=["Product ID", "Product Name"], columns="Region",
                         values="Profit", aggfunc="sum").dropna()
reg_prod["best"] = reg_prod.max(axis=1)
reg_prod["worst"] = reg_prod.min(axis=1)
reg_prod["spread"] = reg_prod["best"] - reg_prod["worst"]

uneven = reg_prod[(reg_prod["best"] > 1000) & (reg_prod["worst"] < 0)]     .sort_values("spread", ascending=False)
print(f"{len(uneven)} products make over $1,000 in one region and lose money in another")
uneven.head(10).round(0)

# ========================================================================
# 248.** Identify customer segments that prefer particular product categories.
# ========================================================================

# %%
pref = pd.crosstab(d["Segment"], d["Category"], values=d["Sales"], aggfunc="sum")
pref_pct = (pref.div(pref.sum(axis=1), axis=0) * 100).round(1)
print("Share of each segment's sales by category (%):")
print(pref_pct.to_string())
print()
print("The mix is almost identical across segments - there is no strong category preference.")

# ========================================================================
# 249.** Determine whether discount policies should vary by product category.
# ========================================================================

# %%
tab = d.pivot_table(index="Discount Band", columns="Category", values="Profit Margin %",
                    aggfunc="mean").round(1)
print("Average profit margin (%) by discount band and category:")
tab

# ========================================================================
# 250.** Based on the complete analysis, recommend five strategies to improve business profitability.
# ========================================================================

# %%
recovered = -d.query("Discount > 0.20")["Profit"].sum()
print("QUANTIFIED OPPORTUNITIES")
print("=" * 62)
print(f"1. Cap discounts at 20%          : +${recovered:,.0f} on the existing order book")
furn = d[d["Category"] == "Furniture"]
print(f"2. Fix Furniture pricing         : Furniture margin is only "
      f"{furn['Profit'].sum()/furn['Sales'].sum()*100:.1f}% on ${furn['Sales'].sum():,.0f} of sales")
central = d[d["Region"] == "Central"]
print(f"3. Repair the Central region     : margin "
      f"{central['Profit'].sum()/central['Sales'].sum()*100:.1f}% vs "
      f"{d[d['Region']=='East']['Profit'].sum()/d[d['Region']=='East']['Sales'].sum()*100:.1f}% in East")
dis = consistency[(consistency["total_profit"] < 0) & (consistency["loss_rate_%"] > 60)]
print(f"4. Drop {len(dis)} chronic-loss products : +${-dis['total_profit'].sum():,.0f}")
print(f"5. Grow Technology (margin "
      f"{d[d['Category']=='Technology']['Profit'].sum()/d[d['Category']=='Technology']['Sales'].sum()*100:.1f}%)")
print("=" * 62)

# ========================================================================
# Section 14 — Critical Thinking and Case Studies
# ========================================================================

# ========================================================================
# 251.** The company has high sales but relatively low profit. Investigate possible reasons using the dataset.
# ========================================================================

# %%
print(f"Sales  : ${d['Sales'].sum():,.0f}")
print(f"Profit : ${d['Profit'].sum():,.0f}")
print(f"Margin : {d['Profit'].sum()/d['Sales'].sum()*100:.2f}%")
print()
print("1) DISCOUNT is the main lever:")
print(f"   Rows discounted above 20%: {(d['Discount']>0.2).sum():,} "
      f"({(d['Discount']>0.2).mean():.1%}) and they sum to ${d.query('Discount > 0.2')['Profit'].sum():,.0f} of profit.")
print()
print("2) MIX: high-sales categories have low margins")
print(d.groupby("Category").apply(
    lambda g: pd.Series({
        "sales_share_%": g["Sales"].sum() / d["Sales"].sum() * 100,
        "margin_%": g["Profit"].sum() / g["Sales"].sum() * 100}),
    include_groups=False).round(2).to_string())
print()
print("3) REGION: one region drags the average down")
print(d.groupby("Region").apply(
    lambda g: pd.Series({"margin_%": g["Profit"].sum() / g["Sales"].sum() * 100}),
    include_groups=False).round(2).to_string())

# ========================================================================
# 252.** Furniture has high sales. Determine whether it is also the most profitable category.
# ========================================================================

# %%
furniture = d[d["Category"] == "Furniture"]
print(f"Furniture sales  : ${furniture['Sales'].sum():,.0f}")
print(f"Furniture profit : ${furniture['Profit'].sum():,.0f}")
print(f"Furniture margin : {furniture['Profit'].sum()/furniture['Sales'].sum()*100:.2f}%")
print()
print("Rank by sales:")
print(d.groupby("Category")["Sales"].sum().rank(ascending=False).astype(int).to_string())
print()
print("Rank by profit:")
print(d.groupby("Category")["Profit"].sum().rank(ascending=False).astype(int).to_string())

# ========================================================================
# 253.** A product has generated $50,000 in sales but only $500 in profit. Explain its business performance.
# ========================================================================

# %%
# Find a real product with a similar profile: high sales, near-zero margin
target = prod.reset_index().copy()
target["margin_%"] = target["profit"] / target["sales"] * 100
low_margin = target[(target["margin_%"] >= 0) & (target["margin_%"] < 4)].copy()
low_margin["distance"] = (low_margin["sales"] - 50000).abs()
example = low_margin.nsmallest(1, "distance").iloc[0]

print("Closest real example in this dataset (sales near $50,000, margin under 4%):")
print(f"  Product : {example['Product Name']}")
print(f"  Category: {example['Category']}")
print(f"  Sales   : ${example['sales']:,.0f}")
print(f"  Profit  : ${example['profit']:,.0f}")
print(f"  Margin  : {example['margin_%']:.2f}%")
print()
print("Interpretation for the $50,000 / $500 product:")
print("  A 1% margin means the product is essentially a pass-through: it occupies")
print("  warehouse space, shipping capacity and sales-team time for almost no return.")
print("  It inflates the revenue line but destroys economic value once overheads are added.")
print("  It should be repriced, bundled, or discontinued.")

# ========================================================================
# 254.** A product has generated $10,000 in sales and $3,000 in profit. Compare its profitability with the previous product.
# ========================================================================

# %%
good_margin = target[(target["margin_%"] > 25) & (target["margin_%"] < 35)].copy()
good_margin["distance2"] = (good_margin["sales"] - 10000).abs()
example2 = good_margin.nsmallest(1, "distance2").iloc[0]
print("Closest real example (sales near $10,000, margin 25-35%):")
print(f"  {example2['Product Name']}")
print(f"  Sales  : ${example2['sales']:,.0f}")
print(f"  Profit : ${example2['profit']:,.0f}")
print(f"  Margin : {example2['margin_%']:.2f}%")
print()
print("Comparison:")
print("  Product A: $50,000 sales, $500 profit  -> 1.0% margin  (low margin)")
print("  Product B: $10,000 sales, $3,000 profit -> 30.0% margin (high margin)")
print()
print("  Product B earns 30x more profit per dollar of revenue than Product A.")
print("  $30,000 of sales through a 30%-margin product earns the same $9,000 profit")
print("  as $900,000 of sales through a 1%-margin product. Revenue alone is therefore")
print("  a misleading measure of product value - margin is what turns sales into profit.")

# ========================================================================
# 255.** Identify five products that should receive more marketing investment.
# ========================================================================

# %%
pr = prod.reset_index()
pr["orders"] = pr["Product ID"].map(d.groupby("Product ID")["Order ID"].nunique())
pr["avg_discount_%"] = (pr["Product ID"].map(d.groupby("Product ID")["Discount"].mean()) * 100).round(1)

pr["margin_%"] = (pr["profit"] / pr["sales"] * 100).round(2)
best = pr[(pr["margin_%"] > 20) & (pr["orders"] < pr["orders"].median())]     .nlargest(5, "profit")
print("High margin, still under-promoted -> scale these up:")
best[["Product Name", "Category", "orders", "sales", "profit", "margin_%", "avg_discount_%"]]

# ========================================================================
# 256.** Identify five products for which discounts should be reduced.
# ========================================================================

# %%
worst = pr[(pr["margin_%"] < 0) & (pr["sales"] > pr["sales"].median())]     .nsmallest(5, "profit")
print("High-volume products that lose money -> cut the discount:")
worst[["Product Name", "Category", "sales", "profit", "margin_%"]]

# ========================================================================
# 257.** Identify five customers who should be considered high-value customers.
# ========================================================================

# %%
hv = cust.copy()
hv["margin_%"] = (hv["profit"] / hv["sales"] * 100).round(2)
hv["avg_order_value"] = (hv["sales"] / hv["orders"]).round(0)
# high value = profitable AND loyal (more than one order)
high_value = hv[(hv["orders"] > 1) & (hv["profit"] > 0)]     .sort_values(["profit", "margin_%"], ascending=False).head(5)
high_value[["orders", "sales", "profit", "margin_%", "avg_order_value"]]

# ========================================================================
# 258.** Identify geographical areas where the company should expand its business.
# ========================================================================

# %%
geo = d.groupby(["Region", "State"]).agg(
    sales=("Sales", "sum"),
    profit=("Profit", "sum"),
    customers=("Customer ID", "nunique"))
geo["margin_%"] = (geo["profit"] / geo["sales"] * 100).round(2)
geo["sales_per_customer"] = (geo["sales"] / geo["customers"]).round(0)

strong = geo[(geo["margin_%"] > 15) & (geo["sales_per_customer"] > geo["sales_per_customer"].median())]     .sort_values("sales_per_customer", ascending=False)
print(f"{len(strong)} state markets are highly profitable with a strong spend per customer")
strong.head(12).round(0)

# ========================================================================
# 259.** Determine whether the company's sales growth is accompanied by profit growth.
# ========================================================================

# %%
g = pd.DataFrame({"sales": yearly_sales, "profit": yearly_profit})
g["sales_growth_%"] = (g["sales"].pct_change() * 100).round(2)
g["profit_growth_%"] = (g["profit"].pct_change() * 100).round(2)
g["margin_%"] = (g["profit"] / g["sales"] * 100).round(2)

fig, ax = plt.subplots(figsize=(9, 4.4))
ax.plot(g.index, g["sales_growth_%"], marker="o", lw=2.2, label="sales growth %")
ax.plot(g.index, g["profit_growth_%"], marker="s", lw=2.2, label="profit growth %")
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Year-over-year sales growth vs profit growth")
ax.set_ylabel("%")
ax.set_xticks(g.index)
ax.legend()
plt.tight_layout()
plt.show()

g

# ========================================================================
# 260.** Develop a strategy to increase sales without significantly reducing profit margins.
# ========================================================================

# %%
# Where is there profit headroom? Sub-categories with margin > 15% and moderate volume.
head = d.groupby("Sub-Category").agg(
    sales=("Sales", "sum"), profit=("Profit", "sum"),
    orders=("Order ID", "nunique"), avg_disc=("Discount", "mean"))
head["margin_%"] = (head["profit"] / head["sales"] * 100).round(1)
head["sales_per_order"] = (head["sales"] / head["orders"]).round(0)

scale_up = head[head["margin_%"] > 15].sort_values("margin_%", ascending=False)
print("Grow these (healthy margin, room to scale):")
scale_up.round(0)

# ========================================================================
# Section 15 — Mini Project: Sales Performance Dashboard
# ========================================================================

# ========================================================================
# Project chosen:** *1. Sales Performance Dashboard* + *7. Business Performance Report*.
# ========================================================================

# %%
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(3, 3, height_ratios=[0.55, 1, 1], hspace=0.45, wspace=0.28)

# ---------- KPI tiles -------------------------------------------------------
kpis = {
    "Total sales": f"${d['Sales'].sum()/1e6:.2f}M",
    "Total profit": f"${d['Profit'].sum()/1e3:.0f}k",
    "Margin": f"{d['Profit'].sum()/d['Sales'].sum()*100:.1f}%",
    "Orders": f"{d['Order ID'].nunique():,}",
    "Customers": f"{d['Customer ID'].nunique():,}",
    "Avg order value": f"${d['Sales'].sum()/d['Order ID'].nunique():,.0f}",
}
# draw all six tiles in one axis
ax_kpi = fig.add_subplot(gs[0, :])
ax_kpi.axis("off")
for i, (label, value) in enumerate(kpis.items()):
    x = 0.02 + i * 0.165
    ax_kpi.add_patch(plt.Rectangle((x, 0.1), 0.15, 0.8, transform=ax_kpi.transAxes,
                                   facecolor="#eef2f7", edgecolor="#4c72b0", lw=1.2))
    ax_kpi.text(x + 0.075, 0.62, value, transform=ax_kpi.transAxes,
                ha="center", va="center", fontsize=17, fontweight="bold", color="#1f3864")
    ax_kpi.text(x + 0.075, 0.3, label, transform=ax_kpi.transAxes,
                ha="center", va="center", fontsize=9, color="#555")

# ---------- monthly sales ----------
ax1 = fig.add_subplot(gs[1, :2])
ax1.plot(monthly.index, monthly.values / 1000, lw=1.8, color="#4c72b0")
ax1.fill_between(monthly.index, monthly.values / 1000, alpha=0.2, color="#4c72b0")
ax1.set_title("Monthly sales ($k)")

# ---------- category margin ----------
ax2 = fig.add_subplot(gs[1, 2])
catm = (d.groupby("Category")["Profit"].sum() / d.groupby("Category")["Sales"].sum() * 100)
ax2.bar(catm.index, catm.values, color=["#c44e52", "#55a868", "#4c72b0"])
ax2.set_title("Margin % by category")
ax2.tick_params(axis="x", rotation=20)
ax2.axhline(d["Profit"].sum() / d["Sales"].sum() * 100, ls="--", c="black", lw=1)
ax2.text(2.35, d["Profit"].sum() / d["Sales"].sum() * 100, "avg", fontsize=8)

# ---------- region sales ----------
ax3 = fig.add_subplot(gs[2, 0])
reg = d.groupby("Region")["Sales"].sum()
ax3.bar(reg.index, reg.values / 1000, color="#8172b2")
ax3.set_title("Sales by region ($k)")
ax3.tick_params(axis="x", rotation=20)

# ---------- discount vs profit ----------
ax4 = fig.add_subplot(gs[2, 1])
ax4.scatter(d["Discount"] * 100, d["Profit"], s=4, alpha=0.25, color="#c44e52")
ax4.axhline(0, color="black", lw=1)
ax4.set_xlim(0, 85)
ax4.set_ylim(-1500, 1500)
ax4.set_title("Discount % vs profit")

# ---------- top sub-categories ----------
ax5 = fig.add_subplot(gs[2, 2])
top_sub = d.groupby("Sub-Category")["Profit"].sum().sort_values().tail(8)
ax5.barh(top_sub.index, top_sub.values / 1000,
         color=["#c44e52" if v < 0 else "#55a868" for v in top_sub.values])
ax5.set_title("Profit by sub-category ($k)")

fig.suptitle("Superstore Sales Performance Dashboard  (2014–2017)", fontsize=15, y=0.97)
plt.show()

# ========================================================================
# Submission requirements checklist
# ========================================================================
