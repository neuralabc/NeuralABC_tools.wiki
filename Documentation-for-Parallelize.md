Frequently in our line of work, for loops take longer than needed to run because they do not take advantage of every processor core. For example, consider the following loop:
```python

processed_data = []
for subject in census:
   subject_data = some_function(subject)
   processed_data.append(subject_data)

```