Frequently in our line of work, for loops take longer than needed to run because they do not take advantage of every processor core. For example, consider the following loop:

```python

processed_data = []
for subject in census:
   subject_data = some_function(subject)
   processed_data.append(subject_data)

```

Snippets such as these pop up frequently in neurophysiological work, e.g. when running masking operations. If our subject count runs into the thousands, we would have to twiddle our thumbs and make small talk for a while. That is because Python does not automatically recruit multiple cores for you. When we have over 100+ cores at our disposal, we are not making the most out of our resources! 
This is where the ```Parallelize``` utility comes into play. ```Parallelize``` will enlist the help of every core available while reducing code clutter. With ```Parallelize```, the above loop reduces to:

```python
processed_data = Parallelize(census, some_function)
```

