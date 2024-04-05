### Table of Contents
1. [Converting DNA Sequence String into NumPy Array](#1-converting-dna-sequence-string-into-numpy-array)


------


### 1. Converting DNA Sequence String into NumPy Array
Numerical Python ([NumPy](https://numpy.org/)) is a main library for the Python programming language, adding support for large, multi-dimensional arrays and matrices, along with a large collection of high-level mathematical functions to operate on these arrays. This library is one the fastest available in Python Data Ecosystem today.

The NumPy core program is compiled and well-optimized C code. Because of that it’s highly recommended to be used in Computational Biology and Bioinformatics for string high performance processing and Machine Learning algorithms. Still many Data Scientists using List/Sets/Dictionary objects for strings manipulation in Python. Some of them complain that Python is very slow when they are writing poor programming codes in their daily work. I always recommend my Data Scientist/Engineer friends take advanced Python programming courses before writing a single line of Python code.

Below is the PyDNA function code to convert a DNA sequence string to NumPy one-dimensional array.

```
[@staticmethod](http://twitter.com/staticmethod)
def dna_sequence_np_array(dna_sequence_string):
    dna_sequence_array = None
    try:
        dna_sequence_string = dna_sequence_string.lower()   
        regex_acgt = re.compile('[^acgt]') 
        if (regex_acgt.search(dna_sequence_string) == None):           
            dna_sequence_array = np.array(list(dna_sequence_string))
        else:       
            dna_sequence_array = None    
    except:               
        print(PyDNA.get_exception_info())
        if PyDNA._app_is_log: PyDNA.write_log_file("error",   PyDNA.get_exception_info())  
    return dna_sequence_array

dna_sequence_string = “ATATATCCCGGGAATTTTCGTAGTTAGGCTGATTTTATTGGCGCGAAAATTTTTT”
dna_np_array = PyDNA.dna_sequence_np_array(dna_sequence_string) 
print(“DNA sequence string:\n{}”.format(dna_sequence_string))
print(“DNA NumPy array:\n{}”.format(dna_np_array))

```

Console:

```
DNA sequence string:
ATATATCCCGGGAATTTTCGTAGTTAGGCTGATTTTATTGGCGCGAAAATTTTTT
DNA NumPy array:
['a' 't' 'a' 't' 'a' 't' 'c' 'c' 'c' 'g' 'g' 'g' 'a' 'a' 't' 't' 't' 't' 'c' 'g' 't' 'a' 'g' 't' 't' 'a' 'g' 'g' 'c' 't' 'g' 'a' 't' 't' 't' 't' 'a' 't' 't' 'g' 'g' 'c' 'g' 'c' 'g' 'a' 'a' 'a' 'a' 't' 't' 't' 't' 't' 't']

```



[Back to top](#table-of-contents)