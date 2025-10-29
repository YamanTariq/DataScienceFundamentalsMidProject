# Data Science Fundamentals Mid Project
A project in which we apply our learnings on the "adult census" dataset from kaggle


to install the requirements please enter the following command:
```
pip install -r requirements.txt
```


## **Dataset Columns Explained:**

### **1. age** (Continuous - Integer)
**Simple**: The person's age in years.

---

### **2. workclass** (Categorical - Nominal)
**What it means**: The type of employment or work sector the person belongs to.

**Categories**:
- **Private**: Works for a private company/business (most common)
- **Self-emp-not-inc**: Self-employed, business NOT incorporated (sole proprietor, freelancer)
- **Self-emp-inc**: Self-employed, business IS incorporated (owns a corporation)
- **Federal-gov**: Works for the federal government
- **Local-gov**: Works for local government (city, county)
- **State-gov**: Works for state government
- **Without-pay**: Working without payment (volunteer, family business)
- **Never-worked**: Has never been employed

**Why it matters**: Different sectors have different pay structures, benefits, and job security. Government jobs might have better benefits but potentially lower salaries than private sector at senior levels.

---

### **3. fnlwgt** (Continuous - Integer) ⚠️ **IMPORTANT TO UNDERSTAND**
**What it means**: "Final weight" - this is a **census sampling weight**.

**Deep explanation**: 
- The census doesn't survey everyone; they sample the population
- This weight estimates **how many people in the population this record represents**
- Higher fnlwgt = this person's characteristics are less common in the sample, so they represent more people
- Used to make the sample representative of the actual population

**For your project**: 
- **You likely DON'T need this column** for your analysis unless you're doing population-level statistical estimates
- It's not a feature that predicts income
- It's a technical artifact of survey methodology
- **Recommendation**: Drop this column during preprocessing

---

### **4. education** (Categorical - Ordinal)
**What it means**: Highest level of education completed.

**Categories** (approximate hierarchy):
- **Preschool, 1st-4th, 5th-6th, 7th-8th, 9th, 10th, 11th, 12th**: Incomplete high school
- **HS-grad**: High school graduate
- **Some-college**: Started college but didn't finish
- **Assoc-voc**: Associate degree (vocational/technical)
- **Assoc-acdm**: Associate degree (academic)
- **Bachelors**: Bachelor's degree
- **Masters**: Master's degree
- **Prof-school**: Professional school (Law, Medicine)
- **Doctorate**: PhD or equivalent

**Why it matters**: Strong predictor of income. This is ordinal data (has a natural order).

---

### **5. education-num** (Continuous - Integer) ⚠️ **REDUNDANT**
**What it means**: Numerical encoding of the education level (1-16 scale).

**Deep explanation**:
- This is simply a numeric representation of the `education` column
- Example: HS-grad = 9, Bachelors = 13, Masters = 14, Doctorate = 16
- It represents years of education or education level rank

**For your project**:
- **This is REDUNDANT with `education`** column
- You should **keep only ONE** of these columns (either `education` or `education-num`)
- **Recommendation**: Keep `education-num` for modeling (easier for algorithms) but use `education` for visualizations (more interpretable)
- These will be highly correlated - you'll see this when you check correlation matrix

---

### **6. marital-status** (Categorical - Nominal)
**What it means**: Marital status of the person.

**Categories**:
- **Married-civ-spouse**: Married with civilian spouse (spouse not in armed forces)
- **Married-spouse-absent**: Married but spouse is absent
- **Married-AF-spouse**: Married to someone in Armed Forces
- **Divorced**: Previously married, now divorced
- **Separated**: Legally separated but not divorced
- **Never-married**: Never been married
- **Widowed**: Spouse has died

**Why it matters**: Marital status can correlate with income due to various factors:
- Married people might have dual incomes
- Marriage might correlate with stability, age, life stage
- Different financial responsibilities

---

### **7. occupation** (Categorical - Nominal)
**What it means**: The type of job/profession.

**Categories include**:
- Tech-support, Craft-repair, Other-service, Sales, Exec-managerial, Prof-specialty, Handlers-cleaners, Machine-op-inspct, Adm-clerical, Farming-fishing, Transport-moving, Priv-house-serv, Protective-serv, Armed-Forces

**Why it matters**: Obvious predictor of income - different jobs pay differently.

---

### **8. relationship** (Categorical - Nominal) ⚠️ **NUANCED**
**What it means**: The person's role in their household/family.

**Categories**:
- **Husband**: Male in a marriage
- **Wife**: Female in a marriage
- **Own-child**: Person is the child in the household
- **Not-in-family**: Lives alone or with non-relatives
- **Other-relative**: Other family member (sibling, parent, etc.)
- **Unmarried**: In relationship but unmarried

**Why it matters**: 
- This gives household context
- "Own-child" likely indicates younger people, possibly students
- "Husband/Wife" overlaps with marital-status

**Important note**: 
- This column might be **partially redundant** with `marital-status`
- Someone who is "Husband" or "Wife" here will likely be "Married-*" in marital-status
- You might consider the correlation between these two columns
- However, they capture slightly different information (family role vs legal status)

---

### **9. race** (Categorical - Nominal)
**What it means**: Racial/ethnic background.

**Categories**:
- White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo, Other

**Why it matters**: Unfortunately, income disparities exist across racial groups due to systemic factors. This can reveal important social insights.

---

### **10. sex** (Categorical - Binary)
**Simple**: Male or Female - biological sex recorded in census.

---

### **11. capital-gain** (Continuous - Integer) ⚠️ **IMPORTANT**
**What it means**: Income from investment sources (NOT from salary/wages).

**Deep explanation**:
- This is profit from selling investments/assets (stocks, real estate, bonds)
- Recorded in dollars
- Example: If you bought stock for $1000 and sold it for $3000, capital-gain = $2000
- **Highly skewed distribution**: Most people have $0 (no investments)
- High earners often have significant capital gains

**Why it matters**: 
- Strong predictor of income category (>50K)
- Indicates wealth beyond just salary
- Shows who has investment income

---

### **12. capital-loss** (Continuous - Integer) ⚠️ **IMPORTANT**
**What it means**: Loss from investment sources.

**Deep explanation**:
- Opposite of capital-gain - money lost on investments
- Also highly skewed (most people = $0)
- Can be used for tax deductions

**Why it matters**:
- Might indicate active investors (even if they lost money that year)
- Less directly predictive of income than capital-gain

**Note**: You might consider creating a **net capital income** feature = capital-gain - capital-loss

---

### **13. hours-per-week** (Continuous - Integer)
**Simple**: Number of hours worked per week. Standard full-time is 40 hours.

---

### **14. native-country** (Categorical - Nominal)
**What it means**: Country of birth/origin.

**Deep explanation**:
- Majority will be "United-States"
- Other countries: Mexico, Philippines, Germany, Puerto-Rico, etc.
- Can reveal immigration patterns and their relationship to income

**For your project**:
- This has **many categories** (40+ countries)
- Might want to group into regions or "US vs Non-US" for simpler analysis
- Many categories will have very few samples

---

### **15. income** (Categorical - Binary) 🎯 **TARGET VARIABLE**
**What it means**: Whether the person earns ≤$50K or >$50K per year.

**Categories**:
- **<=50K**: Earns $50,000 or less annually
- **>50K**: Earns more than $50,000 annually

**Why this threshold**: 
- This dataset is from 1994 census data
- $50K in 1994 ≈ $100K in 2024 (adjusted for inflation)
- This was considered the threshold for "middle-class" vs "upper-middle-class"

**This is your classification target** - predict which category someone falls into.
