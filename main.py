from dotenv import load_dotenv
#helps to format things into string which are eventually sent to LLMs.
#we can run a prompt to many times with different inputs.
from langchain_core.prompts import PromptTemplate 

#chatmodel and wrapper over the OpenAI API, primary interface for interacting with LLM. A standard way langchain helps
#to talk to those LLMs like gpt-4,anthropic claude,
from langchain_openai import ChatOpenAI
from langchain_ollama import  ChatOllama

#langchain chain is a workflow that connects multiple components in LangChain together in a sequence where the output of
#  one step becomes input of the next step

load_dotenv()


def main():
    print("Hello from langchain-course!")

    information="""Osho (pronounced [ˈoːʃoː] ⓘ; born Chandra Mohan Jain; 11 December 1931 – 19 January 1990), also known as Bhagwan Shree Rajneesh,[2] Acharya Rajneesh,[3][1] and simply Rajneesh, was an Indian godman,[4][5] and founder of the new religious movement, the Rajneesh movement.[1] He rejected institutional religions,[6][1][7] insisting that spiritual experience could not be organized into any one system of religious dogma.[8] As a guru, he advocated meditation and taught a unique form called dynamic meditation. Rejecting traditional ascetic practices, he encouraged his followers to embrace life fully while remaining unattached to worldly desires.

Osho said he experienced a spiritual awakening in 1953 at the age of 21.[8] Following several years in academia, in 1966 Osho resigned his post at the University of Jabalpur as a lecturer in philosophy, and began traveling throughout India, becoming known for his criticism of the orthodoxy of mainstream religions,[1][9][10][11] as well as of mainstream political ideologies and of Mahatma Gandhi.[12][13][14] In 1970, Osho spent time in Mumbai initiating followers referred to as "neo-sannyasins".[1] During this period, he expanded his spiritual teachings and commented extensively in discourses on the writings of religious traditions, mystics, bhakti poets, and philosophers from around the world. In 1974, Osho relocated to Pune, where an ashram was established and a variety of therapies, incorporating methods first developed by the Human Potential Movement, were offered to a growing Western following.[15][16] By the late 1970s, the ruling Janata Party government of Morarji Desai curbed the ashram's development and a back tax claim estimated at $5 million.[17]

In 1981, the Rajneesh movement shifted its focus to the United States, where Osho established a commune called Rajneeshpuram in Wasco County, Oregon. The movement ran into conflict with county residents and the state government, and a succession of legal battles concerning the ashram's construction and continued development curtailed its success. In 1985, Osho publicly asked local authorities to investigate his personal secretary Ma Anand Sheela and her close supporters for a number of crimes, including a 1984 mass food-poisoning attack intended to influence county elections, an aborted assassination plot on U.S. attorney Charles H. Turner, the attempted murder of Osho's personal physician, and the bugging of his own living quarters; authorities later convicted several members of the ashram, including Sheela.[18] That year, Osho was deported from the United States on separate immigration-related charges in accordance with an Alford plea.[19][20][21] After his deportation, 21 countries denied him entry.[22]

Osho returned to Mumbai in 1986 and, after a period of public discourse, moved back to Pune in January 1987 to revive his ashram, where he died in 1990.[23][24] Osho's ashram, now known as the Osho International Meditation Resort,[25] and all associated intellectual property, is managed by the registered Osho International Foundation (formerly Rajneesh International Foundation).[26][27] Osho's teachings have had an impact on Western New Age thought,[28][29] and their popularity increased after his death.[
"""
    summary_template="""
given the information {information} about a person I want you to create:
1. a short summary
2. two intresting facts about them
"""

    summary_prompt_template= PromptTemplate(
    input_variables=["information"], template=summary_template
    )

    #llm=ChatOpenAI(temperature=0,model="gpt-5")
    llm=ChatOllama(temperature=0,model="qwen3.5:4b")
    chain=summary_prompt_template | llm
    response=chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
